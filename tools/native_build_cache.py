"""Run-local immutable native build reuse with source, compiler and payload guards."""
from pathlib import Path
import json, shutil
from lica_thermal.cht import sha
from lica_thermal.runner import atomic_json


class NativeBuildCache:
    def __init__(self, root, directory, source, compiler, shape, builder):
        self.root=Path(root);self.directory=Path(directory);self.source=Path(source)
        self.compiler=str(Path(compiler).resolve());self.shape=tuple(shape);self.builder=builder
        paths=[self.root/'tools'/n for n in ['build_native_lowmach.py','build_native_solid.py','build_lica.py','run_native_channel.py']]
        paths+=list((self.root/'src').rglob('*.f90'))
        paths+=[self.source/'src'/f'{n}.f90' for n in ['mod_common','mod_flowarray','lica','lica_sgs']]
        paths.append(Path(self.compiler))
        self.inputs={str(p.resolve()):sha(p) for p in paths}
        self.manifest=None;self.builds=0;self.hits=0

    def __call__(self, source, compiler, folder, env, shape):
        if Path(source).resolve()!=self.source.resolve() or str(Path(compiler).resolve())!=self.compiler or tuple(shape)!=self.shape:
            raise ValueError('Cached native build identity differs')
        if any(sha(Path(p))!=h for p,h in self.inputs.items()):raise ValueError('Native build input changed during execution')
        if self.manifest is None:
            self.directory.mkdir(parents=True,exist_ok=False)
            exe=self.builder(self.source,self.compiler,self.directory/'build',env,self.shape)
            files=[*exe.parent.glob('*.f90'),exe.parent/'provenance.json',exe]
            self.manifest=dict(shape=self.shape,input_sha256=self.inputs,
                               payload_sha256={p.name:sha(p) for p in files})
            atomic_json(self.directory/'manifest.json',self.manifest);self.builds+=1
        if json.loads((self.directory/'manifest.json').read_text())!=json.loads(json.dumps(self.manifest)):
            raise ValueError('Native build cache manifest changed')
        source_dir=self.directory/'build'
        for name,h in self.manifest['payload_sha256'].items():
            if sha(source_dir/name)!=h:raise ValueError('Native build cache payload changed: '+name)
        folder=Path(folder);folder.mkdir(exist_ok=False)
        for name in self.manifest['payload_sha256']:shutil.copy2(source_dir/name,folder/name)
        atomic_json(folder/'cache_reuse.json',dict(cache=str(self.directory.resolve()),
            executable_sha256=self.manifest['payload_sha256']['native_solid_sst.exe'],reuse_index=self.hits))
        self.hits+=1
        return folder/'native_solid_sst.exe'
