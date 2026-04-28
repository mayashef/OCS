"""
Local HTTP server that hosts the channel-selector HTML viewer and auto-loads
a chosen CSV via a `?csv=...` URL parameter.

The HTML file on disk is not modified; the server injects a small bootstrap
<script> on the fly when the viewer page is requested.
"""

import http.server
import socketserver
import webbrowser
from pathlib import Path

import config

VIEWER_HTML_DEFAULT = 'bci_channel_selector.html'

_MARKER = '<!-- AUTO_CSV_LOADER -->'

_BOOTSTRAP = _MARKER + """
<script>
(function(){
  const params = new URLSearchParams(window.location.search);
  const csvPath = params.get('csv');
  if (!csvPath) return;
  function tryLoad(retries){
    if (typeof loadCSV !== 'function' || !document.getElementById('csvIn')){
      if (retries > 0) return setTimeout(()=>tryLoad(retries-1), 50);
      console.error('loadCSV not available');
      return;
    }
    fetch(csvPath).then(r => {
      if (!r.ok) throw new Error('HTTP '+r.status+' for '+csvPath);
      return r.text();
    }).then(text => {
      const filename = csvPath.split('/').pop();
      const file = new File([text], filename, { type: 'text/csv' });
      const dt = new DataTransfer();
      dt.items.add(file);
      const input = document.getElementById('csvIn');
      input.files = dt.files;
      loadCSV(input);
    }).catch(err => {
      console.error('Auto-load CSV failed:', err);
      alert('Auto-load CSV failed: '+err.message);
    });
  }
  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', ()=>tryLoad(40));
  } else {
    tryLoad(40);
  }
})();
</script>
"""


def _make_handler(serve_root, html_name):
    class HTMLPatchingHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(serve_root), **kwargs)

        def log_message(self, fmt, *args):
            pass  # quiet

        def do_GET(self):
            url_path = self.path.split('?', 1)[0]
            if url_path.lstrip('/').endswith(html_name):
                file_path = Path(self.translate_path(url_path))
                if file_path.is_file():
                    try:
                        content = file_path.read_text(
                            encoding='utf-8', errors='replace'
                        )
                    except OSError:
                        return super().do_GET()
                    if _MARKER not in content:
                        if '</body>' in content:
                            content = content.replace(
                                '</body>', _BOOTSTRAP + '\n</body>', 1
                            )
                        else:
                            content += '\n' + _BOOTSTRAP
                    body = content.encode('utf-8')
                    self.send_response(200)
                    self.send_header('Content-Type', 'text/html; charset=utf-8')
                    self.send_header('Content-Length', str(len(body)))
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    self.wfile.write(body)
                    return
            return super().do_GET()

    return HTMLPatchingHandler


def serve_viewer(csv_path, html_name=VIEWER_HTML_DEFAULT, port=0,
                 open_browser=True):
    """
    Start a local HTTP server rooted at the channel-selector V2 directory and
    open the viewer in the default browser with the given CSV auto-loaded.
    Blocks until Ctrl+C.

    Parameters
    ----------
    csv_path : path-like
        CSV to auto-load. Must live under config.CHANNEL_SELECTOR_DIR.
    html_name : str
        Filename of the viewer HTML (must live in CHANNEL_SELECTOR_DIR).
    port : int
        TCP port to bind. 0 = OS picks an ephemeral port.
    open_browser : bool
        Whether to launch the default browser at the viewer URL.
    """
    serve_root = Path(config.CHANNEL_SELECTOR_DIR).resolve()
    csv_path = Path(csv_path).resolve()

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    html_path = serve_root / html_name
    if not html_path.exists():
        raise FileNotFoundError(f"Viewer HTML not found: {html_path}")

    try:
        rel_csv = csv_path.relative_to(serve_root)
    except ValueError as e:
        raise ValueError(
            f"CSV {csv_path} must live under the viewer directory "
            f"({serve_root}) to be served."
        ) from e

    handler = _make_handler(serve_root, html_name)
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(('127.0.0.1', port), handler) as httpd:
        actual_port = httpd.server_address[1]
        url = (f"http://127.0.0.1:{actual_port}/{html_name}"
               f"?csv={rel_csv.as_posix()}")
        print(f"Viewer URL: {url}")
        print("Press Ctrl+C to stop the server.")
        if open_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopping viewer.")
            httpd.shutdown()


def csv_path_for(date_dir, block):
    """Resolve the saved CSV path for a given session/block."""
    return (Path(config.CHANNEL_SELECTOR_DIR) / 'df_matrics_per_day' /
            f"{date_dir}_block_{block}_channel_metrics.csv")
