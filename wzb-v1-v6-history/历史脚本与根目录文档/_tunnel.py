import paramiko, socket, threading, time
from socketserver import ThreadingMixIn, TCPServer, BaseRequestHandler

class SSHForwarder(ThreadingMixIn, TCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, local_port, transport):
        self.transport = transport
        super().__init__(('127.0.0.1', local_port), ForwardHandler)

class ForwardHandler(BaseRequestHandler):
    def handle(self):
        try:
            chan = self.server.transport.open_channel(
                'direct-tcpip',
                ('127.0.0.1', 8800),
                self.client_address)
        except Exception as e:
            print(f'Channel open failed: {e}')
            return
        while True:
            r, w, e = select.select([self.request, chan], [], [], 5)
            if self.request in r:
                data = self.request.recv(4096)
                if not data:
                    break
                chan.send(data)
            if chan in r:
                data = chan.recv(4096)
                if not data:
                    break
                self.request.send(data)
        chan.close()
        self.request.close()

import select

print("Setting up SSH tunnel to server port 8800...")
ssh = paramiko.SSHClient()
ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
ssh.connect('REDACTED_GPU_HOST', port=22, username='REDACTED_USER')

transport = ssh.get_transport()
local_port = 18800

# Use a simple forward approach with threading
def forward(local_sock, remote_chan):
    import select
    try:
        while True:
            r, w, x = select.select([local_sock, remote_chan], [], [], 5)
            if local_sock in r:
                data = local_sock.recv(65536)
                if len(data) == 0:
                    break
                remote_chan.send(data)
            if remote_chan in r:
                data = remote_chan.recv(65536)
                if len(data) == 0:
                    break
                local_sock.send(data)
    except:
        pass
    finally:
        try: local_sock.close()
        except: pass
        try: remote_chan.close()
        except: pass

# Start local listener
server_sock = socket.socket()
server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server_sock.bind(('127.0.0.1', local_port))
server_sock.listen(5)
print(f'SSH tunnel established: http://localhost:{local_port} -> REDACTED_GPU_HOST:8800')
print('Press Ctrl+C to stop')

try:
    while True:
        client_sock, addr = server_sock.accept()
        print(f'New connection from {addr}')
        chan = transport.open_channel('direct-tcpip', ('127.0.0.1', 8800), addr)
        t = threading.Thread(target=forward, args=(client_sock, chan), daemon=True)
        t.start()
except KeyboardInterrupt:
    print('\nShutting down...')
finally:
    server_sock.close()
    ssh.close()
