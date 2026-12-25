"""His own voice taken out with an adaptive filter alone: what is linear in the way from loudspeaker to microphone.
A partitioned-block frequency-domain Kalman filter (Enzner and Vary 2006; Kuech, Mabande and Enzner 2014)."""
import numpy as np

B = 320  # 20 ms at 16 kHz


class Linear:
    def __init__(self, parts=8, a=0.9995, smooth=0.6, p0=1.0):
        self.a, self.smooth = a, smooth
        bins = B + 1
        self.X = np.zeros((parts, bins), np.complex128)  # the last blocks from the loudspeaker
        self.W = np.zeros((parts, bins), np.complex128)
        self.P = np.full((parts, bins), p0)
        self.S = np.full(bins, 1e2)  # what is not his voice: the power per bin
        self.far = np.zeros(2 * B)

    def __call__(self, mic, far, learn=True):
        """mic, far: 320 samples each (float). The microphone without the echo."""
        self.far = np.concatenate((self.far[B:], far))
        self.X = np.roll(self.X, 1, axis=0)
        self.X[0] = np.fft.rfft(self.far)
        e = mic - np.fft.irfft((self.W * self.X).sum(0), 2 * B)[B:]
        if learn and np.dot(far, far) > 1e4 * B / 100:
            E = np.fft.rfft(np.concatenate((np.zeros(B), e)))
            x2 = self.X.real ** 2 + self.X.imag ** 2
            self.S = self.smooth * self.S + (1 - self.smooth) * (E.real ** 2 + E.imag ** 2)
            K = self.P * self.X.conj() / ((self.P * x2).sum(0) + 2 * self.S + 1e-9)
            g = np.fft.irfft(K * E, 2 * B, axis=1)
            g[:, B:] = 0  # each part of the filter is 20 ms long
            self.W = self.a * (self.W + np.fft.rfft(g, axis=1))
            self.P = self.a ** 2 * (1 - 0.5 * (K * self.X).real).clip(0, 1) * self.P + \
                (1 - self.a ** 2) * (self.W.real ** 2 + self.W.imag ** 2)
        return e
