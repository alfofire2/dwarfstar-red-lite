"""http.server's servers without the name lookup of their bind (dev88).

HTTPServer.server_bind() asks the resolver for the name of the address it binds (socket.getfqdn), which no fake
server of these tests needs. Where that lookup is slow every server a test starts waits for it: on GitHub's macOS
runners the fake engine of tests/test_xhard_run.py was not up within that test's 30 s deadline (docs/WHAT_DID_NOT_WORK.md).
"""
import http.server
import socketserver


class QuickHTTPServer(http.server.HTTPServer):
    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]   # as HTTPServer does, the address for the name


class QuickThreadingHTTPServer(socketserver.ThreadingMixIn, QuickHTTPServer):
    daemon_threads = True
