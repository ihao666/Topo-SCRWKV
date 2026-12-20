"""Locate the WKV build tools when launched directly from an IDE on Windows."""

import os
from pathlib import Path
import shutil
import sys


def prepare_windows_build():
    if os.name != 'nt':
        return

    # The portable toolkit is paired with this virtual environment's PyTorch.
    portable_cuda = Path(sys.prefix) / 'cuda-12.8'
    if not (os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')):
        if (portable_cuda / 'bin' / 'nvcc.exe').is_file():
            os.environ['CUDA_HOME'] = str(portable_cuda)
            os.environ['CUDA_PATH'] = str(portable_cuda)

    # timm/MMCV can import cpp_extension before this module is reached.
    extension = sys.modules.get('torch.utils.cpp_extension')
    if extension is not None and extension.CUDA_HOME is None:
        extension.CUDA_HOME = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')

    os.environ['PATH'] = str(Path(sys.executable).parent) + os.pathsep + os.environ['PATH']
    if shutil.which('cl') is None:
        from setuptools._distutils._msvccompiler import _get_vc_env
        try:
            vc_env = _get_vc_env('x64')
        except Exception as exc:
            raise RuntimeError(
                'WKV requires Visual Studio 2022 Build Tools with the C++ workload.'
            ) from exc
        os.environ.update({key.upper(): value for key, value in vc_env.items()})
    os.environ['DISTUTILS_USE_SDK'] = '1'


def portable_wkv_sources(directory):
    """Stage byte-identical kernels when Windows Ninja cannot read Unicode paths."""
    import hashlib
    import tempfile
    source=Path(directory)
    paths=[source/'bi_wkv.cpp',source/'bi_wkv_kernel.cu']
    if os.name!='nt' or all(str(p).isascii() for p in paths):
        return [str(p) for p in paths]
    content=[p.read_bytes() for p in paths]
    digest=hashlib.sha256(b''.join(content)).hexdigest()[:20]
    target=Path(tempfile.gettempdir())/'scrwkv_wkv_sources'/digest
    if not str(target).isascii():
        raise RuntimeError('CUDA compilation requires an ASCII-only TEMP path on Windows')
    target.mkdir(parents=True,exist_ok=True)
    result=[]
    for p,data in zip(paths,content):
        out=target/p.name
        if not out.exists() or out.read_bytes()!=data:
            temporary=out.with_suffix(out.suffix+'.tmp')
            temporary.write_bytes(data)
            temporary.replace(out)
        if out.read_bytes()!=data:
            raise RuntimeError('CUDA source staging verification failed')
        result.append(str(out))
    return result
