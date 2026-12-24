"""Embed exact frozen feature/inference sources + unqualified artifact.
No activation option. A future admitted model requires a separate reviewed
adapter/artifact and predeclared approval. Standalone notebook uses an
isolated module namespace to avoid collisions with native V71 globals.
"""
from pathlib import Path
import argparse,hashlib,json,re
HERE=Path(__file__).resolve().parent
SOURCES={
 'spec.py':'9493e016d4f9aaf5002789cb6eff040b1df39438eff7d9afab243d031a214334',
 'features_physical.py':'4318204ad0ffa12773335c63d53ef9e2222797d4d3ab18b79bcf596f79ff8178',
 'tank_features.py':'a7cb8b87e42b75528e71d332100e6320f5a78c2adbdce70aed0d38638f16270f',
 'tank_enriched_features.py':'642bd11721a9a503f3973c8ce10a5c9bb03bbd6b4fa03bd243f7f726b845e33b',
 'tank_enriched_survival.py':'a0e6f5d7c267d69187573127f91e3b1c971fb5ce6442e46832544398ac9431f8',
}

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def bundle(root,artifact,artifact_sha):
    assert sha(artifact)==artifact_sha
    raw=Path(artifact).read_bytes();payload=json.loads(raw)
    assert payload.get('qualified_for_control') is False,'shadow builder never activates a qualified model'
    modules=[]
    for name,pin in SOURCES.items():
        path=Path(root)/name
        assert sha(path)==pin,(name,'inference source changed; revalidate before bundle')
        src=path.read_text()
        # The original modules are run together in a PRIVATE namespace;
        # remove only imports referring to earlier bundled local modules.
        src=re.sub(r'^from (?:spec|tank_features|tank_enriched_features) import [^\n]+\n','',src,flags=re.M)
        modules.append((name,src))
    adapter=(HERE/'shadow_adapter.py').read_text()
    out='import json as _tank_json\nimport hashlib as _tank_hashlib\n'
    out+=f'_TANK_PREDICTOR_ARTIFACT_SHA256={artifact_sha!r}\n'
    out+=f'_TANK_ARTIFACT_TEXT={raw.decode()!r}\n'
    out+="assert _tank_hashlib.sha256(_TANK_ARTIFACT_TEXT.encode()).hexdigest()==_TANK_PREDICTOR_ARTIFACT_SHA256\n"
    out+="_TANK_FORECAST_ARTIFACT=_tank_json.loads(_TANK_ARTIFACT_TEXT)\n"
    out+=f'_TANK_BUNDLED_SOURCE_HASHES={SOURCES!r}\n'
    out+="_TANK_FORECAST_NS={'__name__':'_isolated_tank_forecast_runtime'}\n"
    for name,src in modules:out+=f"exec(compile({src!r},{name!r},'exec'),_TANK_FORECAST_NS)\n"
    out+=adapter
    compile(out,'shadow predictor research bundle','exec')
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source-root',required=True,type=Path)
    p.add_argument('--artifact',required=True,type=Path);p.add_argument('--artifact-sha',required=True)
    p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    text=bundle(a.source_root,a.artifact,a.artifact_sha)
    with a.out.open('x') as f:f.write(text)
    print(sha(a.out))
