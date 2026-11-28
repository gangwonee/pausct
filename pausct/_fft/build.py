import os
from pathlib import Path
import shutil
import subprocess
from jax.extend import ffi
from nvidia import cufft, cuda_runtime


def build():
    cuda = os.environ.get('CUDA_HOME')
    nvcc = shutil.which('nvcc')
    if cuda is None and nvcc is None:
        raise RuntimeError('Set CUDA_HOME to a CUDA 12 toolkit directory.')
    cuda = Path(cuda) if cuda else Path(nvcc).resolve().parents[1]
    cufft_path = Path(cufft.__path__[0])
    runtime_path = Path(cuda_runtime.__path__[0])
    folder = Path(__file__).resolve().parent
    target = folder / '_cufft.so'
    temporary = folder / '_cufft.so.tmp'
    library_paths = ['$ORIGIN/../../nvidia/cufft/lib',
                     '$ORIGIN/../../nvidia/cuda_runtime/lib',
                     str(cufft_path / 'lib'), str(runtime_path / 'lib')]
    command = [os.environ.get('CXX', 'g++'), '-O3', '-std=c++17', '-shared', '-fPIC',
               '-I'+ffi.include_dir(), f'-I{cuda}/include', f'-I{cufft_path}/include',
               str(folder / '_cufft.cc'), str(cufft_path / 'lib/libcufft.so.11'),
               str(runtime_path / 'lib/libcudart.so.12'),
               '-Wl,-rpath,'+':'.join(library_paths), '-o', str(temporary)]
    subprocess.run(command, check=True)
    temporary.replace(target)
    print(target)


if __name__ == '__main__':
    build()
