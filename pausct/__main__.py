import os


if __name__ == '__main__':
    os.environ['PAUSCT_FFT'] = 'jax'
    from ._fft.build import build
    build()
