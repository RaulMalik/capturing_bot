import socket, json, time


class Bot:
    def __init__(self, ip='172.20.10.7', port=9999, timeout=10.0):
        self.ip, self.port, self.timeout = ip, port, timeout
        self.s = None
        self.buf = b''
        self._connect()

    def _connect(self):
        self.s = socket.socket()
        self.s.settimeout(self.timeout)
        self.s.connect((self.ip, self.port))
        self.buf = b''

    def _reconnect(self, tries=6):
        """Re-establish the link after a drop (flaky hotspot). Returns success."""
        for i in range(tries):
            try:
                try:
                    self.s.close()
                except OSError:
                    pass
                time.sleep(min(0.5 * (i + 1), 2.0))
                self._connect()
                print("  [bot] reconnected to {}:{}".format(self.ip, self.port))
                return True
            except OSError:
                continue
        return False

    def send(self, **kwargs):
        msg = (json.dumps(kwargs) + '\n').encode()
        for attempt in range(2):
            try:
                self.s.sendall(msg)
                while b'\n' not in self.buf:
                    chunk = self.s.recv(1024)
                    if not chunk:
                        raise ConnectionError("server closed the connection")
                    self.buf += chunk
                line, self.buf = self.buf.split(b'\n', 1)
                return json.loads(line.decode())
            except (OSError, ConnectionError) as e:
                if attempt == 0:
                    print("  [bot] link error ({}), reconnecting...".format(type(e).__name__))
                    if self._reconnect():
                        continue
                raise

    def drive(self, l, r): return self.send(cmd='drive', left=l, right=r)
    def stop(self): return self.send(cmd='stop')
    def gyro(self): return self.send(cmd='gyro')['angle']
    def gyro_reset(self): return self.send(cmd='gyro_reset')
    def sonar(self): return self.send(cmd='sonar')['cm']
    def scoop(self, on, speed=50): return self.send(cmd='scoop', on=on, speed=speed)
    def scoop_reset(self): return self.send(cmd='scoop_reset')
    def scoop_pos(self): return self.send(cmd='scoop_pos')['pos']
    def scoop_to(self, target, speed=40): return self.send(cmd='scoop_to', target=target, speed=speed)
    def turn_to(self, target, tol=2.0, timeout=4.0, max_speed=35, kp=1.2):
        return self.send(cmd='turn_to', target=target, tol=tol,
                         timeout=timeout, max_speed=max_speed, kp=kp)
    def ping(self): return self.send(cmd='ping')
    def close(self):
        try:
            self.s.close()
        except OSError:
            pass


if __name__ == '__main__':
    import time
    b = Bot()
    print("ping:", b.ping())
    print("gyro:", b.gyro())
    print("sonar:", b.sonar(), "cm")
    b.drive(20, 20); time.sleep(1); b.stop()
    print("done")
    b.close()
