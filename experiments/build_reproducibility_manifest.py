"""Read-only inventory of retained research inputs and collection provenance.

Writes only results/revision/reproducibility_v2. Never imports the API client;
the retained parser is extracted as an AST with no networking or environment
loading code. Git timestamps are retention evidence, not request timestamps.
"""
import ast
from collections import Counter
import contextlib
import csv
import dataclasses
import hashlib
from importlib.metadata import version
import io
import json
import math
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import zipfile
import zlib

from PIL import Image
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.data_loader import load_dataset,sample_pilot

OUT=ROOT/'results/revision/reproducibility_v2'
APRIL='1a61a71ff'
AUGUST='e315e04a0'
RECOLLECTED=['gemini-3.1-flash-lite','gemini-3.1-pro','ui-tars-1.5']
FILES={}


def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def git(*args):return subprocess.check_output(['git',*args],cwd=ROOT).decode()
def write_csv(name,rows,columns=None):
    pd.DataFrame(rows,columns=columns).to_csv(OUT/name,index=False)
def write_json(name,d):
    (OUT/name).write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n')
def objects(rev,path):
    out={}
    for line in git('ls-tree','-r','-z',rev,'--',path).split('\0'):
        if line:
            info,name=line.split('\t',1);out[name]=info.split()[2]
    return out
def record(path,role):
    rel=str(path.relative_to(ROOT))
    if rel not in FILES:
        b=path.read_bytes();obj=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
        FILES[rel]=dict(path=rel,role=role,bytes=len(b),sha256=sha_bytes(b),git_blob_sha1=obj)
    return FILES[rel]


def source_config(source):
    tree=ast.parse(source)
    constants={n.targets[0].id:n.value for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)}
    functions={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    calls=[]
    for name in ['predict_saliency','predict_saliency_async']:
        if name not in functions:continue
        for node in ast.walk(functions[name]):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in ['send','send_async']:
                calls.append(dict(function=name,parameters={k.arg:ast.unparse(k.value) for k in node.keywords}))
    provider=ast.unparse(constants['PROVIDER_PREFS']) if 'PROVIDER_PREFS' in constants else None
    schema=None
    for node in ast.walk(tree):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='ChatJSONSchemaConfig':
            schema={k.arg:ast.literal_eval(k.value) for k in node.keywords if k.arg in ['name','strict','schema_']}
            break
    return dict(source_sha256=sha_bytes(source.encode()),prompt=ast.literal_eval(constants['SALIENCY_PROMPT']),
        model_ids=ast.literal_eval(constants['MODELS']),request_calls=calls,provider_preferences_source=provider,
        response_schema=schema,image_encoder_source=ast.get_source_segment(source,functions['_encode_image']),
        image_resize_implemented='thumbnail' in ast.unparse(functions['_encode_image']),
        parser_source_sha256=sha_bytes(ast.get_source_segment(source,functions['_parse_gaze_points']).encode()))


def collect_sources():
    current=(ROOT/'src/vlm/openrouter.py').read_text();config=source_config(current)
    prompt=config['prompt'];hist=[];prompt_hashes=set()
    for row in git('log','--reverse','--format=%H %cI','--','src/vlm/openrouter.py').splitlines():
        commit,date=row.split(' ',1);src=git('show',commit+':src/vlm/openrouter.py');c=source_config(src)
        prompt_hashes.add(sha_bytes(c['prompt'].encode()))
        c.update(commit=commit,git_committer_time=date,evidence='versioned source configuration, not per-request payload')
        c.pop('prompt');hist.append(c)
    assert prompt_hashes=={sha_bytes(prompt.encode())}
    old=git('show',APRIL+':src/vlm/openrouter.py');aug=git('show','d9887883b:src/vlm/openrouter.py')
    assert current==aug
    (OUT/'source_snapshots').mkdir(exist_ok=True)
    (OUT/'source_snapshots/client_april.py').write_text(old)
    (OUT/'source_snapshots/client_august.py').write_text(aug)
    # Exact strings, including trailing newlines, are preserved in standalone files.
    prompts={'base':prompt}
    for node in ast.parse((ROOT/'experiments/run_ablation.py').read_text()).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            mapping={'FREE_N_PROMPT':'free_n','FIRST1S_PROMPT':'first1s'}
            if node.targets[0].id in mapping:
                a,b=[ast.literal_eval(v) for v in node.value.args]
                assert prompt.count(a)==1;prompts[mapping[node.targets[0].id]]=prompt.replace(a,b)
    (OUT/'prompts').mkdir(exist_ok=True)
    prompt_manifest=[]
    for variant,text in prompts.items():
        (OUT/f'prompts/{variant}.txt').write_text(text)
        prompt_manifest.append(dict(variant=variant,path=f'prompts/{variant}.txt',sha256=sha_bytes(text.encode()),
            provenance='retained source strings; actual per-request payloads not retained'))
    write_json('prompt_manifest.json',prompt_manifest)
    write_json('client_configuration_history.json',hist)
    write_json('model_registry.json',dict(models=config['model_ids'],source='src/vlm/openrouter.py',
        source_sha256=config['source_sha256'],april_and_august_ids_identical=config['model_ids']==source_config(old)['model_ids'],
        qualification='Configured API identifiers, not server-returned per-response identifiers or immutable backend guarantees.'))
    assert all('seed' not in call['parameters'] for version in hist for call in version['request_calls'])
    write_json('request_configuration.json',dict(
        current_and_august=config,april_full=source_config(old),
        generation_seed={'status': 'not_specified', 'evidence': 'No seed parameter in API calls in the 12 retained client source versions.', 'distinction': 'Image-sampling, participant-partition and bootstrap seeds are analysis settings, not API generation seeds.'},
        response_storage={'requested_content': 'JSON gaze coordinates and intensity weights.', 'coordinate_json': 'Point list serialized after client-side numeric processing.', 'april_processing': 'Decode JSON; extract point list; convert x/y/intensity to float; clamp each to [0,1]; serialize the list.', 'august_processing': 'Decode JSON; filter incomplete points; infer scale divisors; rescale and clamp; serialize the list.', 'pre_parsing_message': 'Separately saved response.choices[0].message.content before the client parser, after configured service/plugins.', 'legacy_raw_fields': 'raw_path and retained_raw_messages describe additional pre-parsing copies, not whether coordinate JSON is present.', 'retention_boundary': 'April, pilot and ablation retain coordinate JSON without separate pre-parsing message copies.'},
        message_shape=[{'role':'user','content':[{'type':'text','text':'exact bytes from prompts/<variant>.txt'},
                                               {'type':'image_url','image_url':{'url':'data:<media-type>;base64,<encoded-image>'}}]}],
        request_record_limitations=['No per-request payload, request ID, response envelope, response timestamp, token-usage or serving-provider log retained in the audited collections.',
            'Saved raw responses are response.choices[0].message.content after the configured service/plugins, not an untouched transport envelope.',
            'Only Google models have provider order Google AI Studio with allow_fallbacks=False in both April-full and August source; no explicit provider pin for OpenAI, Anthropic, Qwen or ByteDance.',
            'Temperature is 0.1. Full-collection-era source uses max_tokens=8192 and strict object schema with points. Early pilot-era source includes 4096-token and less constrained response configurations.',
            'Image resizing exists in August source but not April source. Actual affected files are listed separately.',
            'A prompt asking for a JSON array and a response schema requiring an object containing points are both retained verbatim; the parser accepts both forms.']))
    keep=[]
    for node in ast.parse(current).body:
        if isinstance(node,(ast.FunctionDef,ast.ClassDef)) and node.name in ['GazePoint','_axis_divisor','_rescale_value','_parse_gaze_points']:keep.append(node)
        if isinstance(node,ast.Assign) and any(isinstance(n,ast.Name) and n.id=='_PIXEL_COORD_MODELS' for n in node.targets):keep.append(node)
    ns={'dataclass':dataclasses.dataclass,'json':json}
    exec(compile(ast.Module(body=keep,type_ignores=[]),'retained_parser_only','exec'),ns)
    return config['model_ids'],ns['_parse_gaze_points'],len(hist)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    models,parse,n_client_versions=collect_sources()
    samples=load_dataset(ROOT/'data','7s');sample_by_id={s.image_id:s for s in samples};ids=sorted(sample_by_id)
    pilot_ids=sorted(s.image_id for s in sample_pilot(samples,10,42))
    ablation_ids=sorted(s.image_id for s in sample_pilot(samples,50,202))
    diagnostic_ids=sorted(s.image_id for s in sample_pilot(samples,4,7))
    dims={};encoding=[];external=[];image_archive_mismatches=[]
    with zipfile.ZipFile(ROOT/'data/UEyes_dataset.zip') as archive:
        for s in samples:
            b=s.image_path.read_bytes();im=Image.open(io.BytesIO(b));dims[s.image_id]=im.size
            zi=archive.getinfo('UEyes_dataset/images/'+s.image_path.name)
            matches=len(b)==zi.file_size and zlib.crc32(b)&0xffffffff==zi.CRC
            if not matches:image_archive_mismatches.append(s.image_id)
            affected=len(b)*4//3>5*1024*1024
            after=im.copy()
            if affected and max(im.size)>2048:after.thumbnail((2048,2048))
            encoding.append(dict(image_id=s.image_id,filename=s.image_path.name,category=s.category,bytes=len(b),
                sha256=sha_bytes(b),width=im.width,height=im.height,august_reencode=affected,
                august_width=after.width,august_height=after.height,
                in_ablation=s.image_id in ablation_ids,in_pilot=s.image_id in pilot_ids,
                in_diagnostic=s.image_id in diagnostic_ids,archive_crc_and_size_match=matches))
            external.append(dict(path=str(s.image_path.relative_to(ROOT)),sha256=sha_bytes(b),role='external_UEyes_image'))
    assert not image_archive_mismatches
    write_csv('image_encoding_audit.csv',encoding)
    integrity_source=OUT/'dataset_integrity.json'
    if not integrity_source.exists():integrity_source=Path('/private/tmp/uigaze_dataset_integrity.json')
    dataset_integrity=json.loads(integrity_source.read_text())
    write_json('dataset_integrity.json',dataset_integrity)
    write_json('dataset_provenance.json',dict(
        official_record='https://zenodo.org/records/8010312',official_metadata='https://zenodo.org/api/records/8010312',
        doi='10.5281/zenodo.8010312',version='v1',publication_date='2023-06-06',metadata_checked_on='2026-11-08',
        official_license_id='cc-by-4.0',official_archive_filename='UEyes_dataset.zip',
        integrity=dataset_integrity,additional_source_images_verified=len(encoding),image_archive_mismatches=image_archive_mismatches,
        metadata_filename='image_types.csv',metadata_note='The actual archive and working tree contain image_types.csv; the bundled README says info.csv. These are not interchangeable undocumented inputs.',
        distribution='External UEyes dependency; local inventory records hashes and provenance, not a new publication or bundled redistribution.',
        source_authorship='Jiang et al., UEyes: Understanding Visual Saliency across User Interface Types, CHI 2023; doi:10.1145/3544548.3581096'))
    full_manifest=json.loads((ROOT/'results/revision/full_v2/manifest.json').read_text())
    for rel,h in full_manifest['input_sha256'].items():
        if rel.startswith('data/'):external.append(dict(path=rel,sha256=h,role='external_UEyes_evaluation_input'))
    write_csv('external_data_files.csv',external)
    april=objects(APRIL,'results');august=objects(AUGUST,'results');head_objects=objects('HEAD','results')
    tracked=set(filter(None,git('ls-files','-z').split('\0')))
    # Collection specifications are fixed before examining scores.
    specs=[]
    for m in models:
        specs.append(dict(collection='full_final',model=m,variant='base',path=f'results/full/predictions/{m}',
            ids=ids,runs=range(1,4),reported_month='2026-08' if m in RECOLLECTED else '2026-04',
            date_basis='submitted manuscript plus corresponding retained Git snapshot',
            parser='scale_aware' if m in RECOLLECTED else 'clamp_only',raw_path=f'results/full/raw_responses/{m}'))
        specs.append(dict(collection='pilot',model=m,variant='base',path=f'results/pilot/predictions/{m}',
            ids=pilot_ids,runs=range(1,11),reported_month='',date_basis='April 2026 Git retention; exact call times and per-call configuration not recorded',
            parser='clamp_only_source_era',raw_path=f'results/pilot/raw_responses/{m}'))
    for m in RECOLLECTED:
        specs.append(dict(collection='full_april_backup',model=m,variant='base',path=f'results/full/predictions_clamped_backup/{m}',
            ids=ids,runs=range(1,4),reported_month='2026-04',date_basis='submitted manuscript; compare backup bytes with April prediction snapshot',
            parser='clamp_only',raw_path=''))
    for m in ['gpt-5.4','claude-opus-4.6','qwen-3.5-plus']:
        for variant in ['base','first1s','free_n']:
            specs.append(dict(collection='ablation',model=m,variant=variant,path=f'results/ablation/predictions/{m}/{variant}',
                ids=ablation_ids,runs=[1],reported_month='2026-08',date_basis='submitted manuscript and August Git retention',
                parser='scale_aware_source_era_no_raw_to_replay',raw_path=''))
    predictions=[];collections=[];raw_rows=[];mismatches=[];raw_warnings=[]
    for spec in specs:
        counts=Counter();earliest=git('log','--reverse','--format=%H %cI','--',spec['path']).splitlines()
        first_commit,first_time=earliest[0].split(' ',1) if earliest else ('','')
        expected_names={f'{i}_run{r:02d}.json' for i in spec['ids'] for r in spec['runs']}
        found={p.name for p in (ROOT/spec['path']).glob('*.json')};assert not found-expected_names
        for iid in spec['ids']:
            for run in spec['runs']:
                p=ROOT/spec['path']/f'{iid}_run{run:02d}.json';rel=str(p.relative_to(ROOT))
                row=dict(collection=spec['collection'],model=spec['model'],model_id=models[spec['model']],variant=spec['variant'],
                    image_id=iid,category=sample_by_id[iid].category,run=run,path=rel,status='missing',n_points=0,
                    sha256='',raw_path='',raw_sha256='',raw_reparse_match='',reported_collection_month=spec['reported_month'],
                    exact_request_timestamp='',april_snapshot_match='',august_snapshot_match='')
                if p.exists():
                    fr=record(p,'retained_parsed_prediction' if spec['collection']!='full_april_backup' else 'historical_clamped_prediction')
                    points=json.loads(p.read_text());assert isinstance(points,list)
                    for q in points:
                        assert all(k in q and isinstance(q[k],(int,float)) and math.isfinite(q[k]) and 0<=q[k]<=1 for k in ['x','y','intensity'])
                    row.update(status='nonempty' if points else 'empty',n_points=len(points),sha256=fr['sha256'])
                    apr_path=rel.replace('predictions_clamped_backup/','predictions/') if spec['collection']=='full_april_backup' else rel
                    row['april_snapshot_match']=fr['git_blob_sha1']==april[apr_path] if apr_path in april else ''
                    row['august_snapshot_match']=fr['git_blob_sha1']==august[rel] if rel in august else ''
                    if spec['raw_path']:
                        rp=ROOT/spec['raw_path']/f'run{run:02d}'/f'{iid}.txt'
                        if rp.exists():
                            rf=record(rp,'retained_response_message_content');out=io.StringIO()
                            with contextlib.redirect_stdout(out):fresh=[dataclasses.asdict(q) for q in parse(rp.read_text(),image_size=dims[iid],model=spec['model'])]
                            match=fresh==points
                            if not match:mismatches.append(rel)
                            if out.getvalue():raw_warnings.append(dict(path=str(rp.relative_to(ROOT)),warning=out.getvalue()))
                            row.update(raw_path=str(rp.relative_to(ROOT)),raw_sha256=rf['sha256'],raw_reparse_match=match)
                            raw_rows.append(dict(collection=spec['collection'],model=spec['model'],image_id=iid,run=run,
                                path=str(rp.relative_to(ROOT)),sha256=rf['sha256'],prediction_path=rel,
                                prediction_sha256=fr['sha256'],reparse_match=match,contains_request_timestamp=False))
                    counts['files']+=1;counts[row['status']]+=1
                    counts['raw']+=bool(row['raw_path']);counts['april_match']+=row['april_snapshot_match'] is True
                    counts['august_match']+=row['august_snapshot_match'] is True
                else:counts['missing']+=1
                predictions.append(row)
        collections.append(dict(collection=spec['collection'],model=spec['model'],model_id=models[spec['model']],variant=spec['variant'],
            expected_images=len(spec['ids']),expected_runs=len(spec['runs']),expected_slots=len(expected_names),
            retained_files=counts['files'],nonempty_predictions=counts['nonempty'],empty_predictions=counts['empty'],
            missing_predictions=counts['missing'],retained_raw_messages=counts['raw'],
            matches_april_snapshot=counts['april_match'],matches_august_snapshot=counts['august_match'],
            reported_collection_month=spec['reported_month'],exact_collection_dates='not retained',date_evidence=spec['date_basis'],
            first_path_git_commit=first_commit,first_path_git_retention_time=first_time,
            parser_evidence=spec['parser'],path=spec['path']))
        print(spec['collection'],spec['model'],spec['variant'],dict(counts),flush=True)
    # Diagnostic responses are a separate collection, not full-study runs.
    diagnostic=[]
    for m in RECOLLECTED:
        paths=sorted((ROOT/f'results/full/diagnosis/{m}').glob('*.txt'))
        assert {p.stem for p in paths}==set(diagnostic_ids)
        for p in paths:
            fr=record(p,'diagnostic_response_message_content')
            raw_rows.append(dict(collection='diagnostic',model=m,image_id=p.stem,run='',path=str(p.relative_to(ROOT)),
                sha256=fr['sha256'],prediction_path='',prediction_sha256='',reparse_match='',contains_request_timestamp=False))
        diagnostic.append(dict(model=m,n_images=len(paths),retained_raw_messages=len(paths),sample_seed=7,
            reported_month='',date_evidence='August Git retention; diagnostic source and manuscript describe the recollection investigation'))
    write_csv('prediction_index.csv',predictions)
    write_csv('collections.csv',collections)
    write_csv('raw_response_index.csv',raw_rows)
    write_csv('diagnostic_collections.csv',diagnostic)
    write_csv('missing_or_empty_predictions.csv',[r for r in predictions if r['status']!='nonempty'])
    write_json('raw_reparse_verification.json',dict(reparsed=sum(bool(r['raw_path']) for r in predictions),
        mismatches=mismatches,warnings=raw_warnings,parser_executed_without_api_client=True))
    assert not mismatches
    # Detect any orphan raw file rather than silently assuming every message has
    # a parsed prediction. Include diagnostics in their separate index above.
    raw_set={r['path'] for r in raw_rows}
    actual={str(p.relative_to(ROOT)) for base in ['results/full/raw_responses','results/pilot/raw_responses','results/full/diagnosis']
            for p in (ROOT/base).rglob('*.txt')}
    assert raw_set==actual, ('unindexed raw message',sorted(actual-raw_set)[:5])
    # Inventory canonical revision outputs and historical analyses distinctly.
    for base,role in [('results/revision/full_v2','canonical_v2_result'),('results/revision/robustness_v2','canonical_v2_result'),
                      ('results/revision/ablation_v2','canonical_v2_result'),('results/revision/category_consensus_v2','canonical_v2_result'),
                      ('results/revision/prior_kernel','historical_audit_and_kernel_subset'),
                      ('results/revision/protocol_v1_sources','historical_v1_code'),
                      ('results/full/clamped_era','historical_v1_result'),('results/full/parser_vs_time','historical_v1_result'),
                      ('results/full/scale_audit','historical_parser_audit'),('results/full/baselines','baseline_cache_and_v1_scores')]:
        for p in (ROOT/base).rglob('*'):
            if p.is_file() and p.suffix in ['.csv','.json','.txt','.npz','.py','.png','.pdf'] and not p.name.startswith('.'):
                record(p,role)
    for base in ['results/full/1s','results/full/3s','results/full/7s','results/full/human_ceiling',
                 'results/full/output_behavior','results/full/sigma_sensitivity','results/full/stats',
                 'results/pilot/1s','results/pilot/3s','results/pilot/7s','results/pilot/baselines']:
        for p in (ROOT/base).rglob('*'):
            if p.is_file() and p.suffix in ['.csv','.json','.npz'] and not p.name.startswith('.'):
                record(p,'historical_v1_result')
    for name in ['results/ablation/raw_metrics.csv','results/ablation/summary.csv','results/full/diagnosis/summary.json']:
        record(ROOT/name,'historical_v1_result')
    for base in ['src','experiments','tests']:
        for p in (ROOT/base).rglob('*.py'):record(p,'evaluation_or_collection_code')
    for name in ['pyproject.toml','uv.lock','LICENSE']:
        record(ROOT/name,'project_dependency_or_license')
    # Checkpoints and raw human-log caches are regenerable intermediates, not
    # silently presented as a complete minimal export bundle.
    for row in FILES.values():
        row['tracked_at_audit']=row['path'] in tracked
        row['matches_head_blob']=row['git_blob_sha1']==head_objects[row['path']] if row['path'] in head_objects else ''
    write_csv('release_files.csv',sorted(FILES.values(),key=lambda r:r['path']))
    versions={p:version(p) for p in ['numpy','scipy','pandas','Pillow','matplotlib','scikit-image','openrouter','python-dotenv','pingouin','scikit-posthocs']}
    write_json('environment.json',dict(python=platform.python_version(),packages=versions,
        collection_environment='Historical dependency lock and pyproject retained; installed current versions do not prove the environment of every past request.',
        evaluation_environment='Versions of packages available to the completed v2 reanalyses; clean-machine installation has not been revalidated.'))
    (OUT/'requirements-evaluation.txt').write_text('\n'.join(f'{p}=={versions[p]}' for p in ['numpy','scipy','pandas','Pillow','matplotlib'])+'\n')
    summary=dict(audit_date='2026-11-08',status='local inventory and documentation; not uploaded or published',
        full_predictions=sum(c['nonempty_predictions'] for c in collections if c['collection']=='full_final'),
        full_raw_messages=sum(c['retained_raw_messages'] for c in collections if c['collection']=='full_final'),
        backup_predictions=sum(c['nonempty_predictions'] for c in collections if c['collection']=='full_april_backup'),
        pilot_predictions=sum(c['nonempty_predictions'] for c in collections if c['collection']=='pilot'),
        ablation_files=sum(c['retained_files'] for c in collections if c['collection']=='ablation'),
        ablation_nonempty=sum(c['nonempty_predictions'] for c in collections if c['collection']=='ablation'),
        diagnostic_raw_messages=len(diagnostic_ids)*3,raw_parser_mismatches=len(mismatches),
        raw_orphans=0,source_client_versions_inspected=n_client_versions,base_prompt_identical_in_all_client_versions=True,
        image_reencoding_changes=[r['image_id'] for r in encoding if r['august_reencode']],
        changed_images_in_ablation=[r['image_id'] for r in encoding if r['august_reencode'] and r['in_ablation']],
        indexed_release_files=len(FILES),indexed_external_data_files=len(external),
        april_backup_all_match=all(c['matches_april_snapshot']==c['retained_files'] for c in collections if c['collection']=='full_april_backup'),
        april_final_six_all_match=all(c['matches_april_snapshot']==c['retained_files'] for c in collections if c['collection']=='full_final' and c['model'] not in RECOLLECTED),
        git_head_at_audit=git('rev-parse','HEAD').strip(),source_sha256=sha_bytes(Path(__file__).read_bytes()),
        release_boundaries=['Local files are retained; existing remote release contents were not inspected.',
            'release_files.csv is an allowlisted retained-file index, not a published bundle or a completeness claim about request logs.',
            'External UEyes data is indexed separately. Rebuildable gzip checkpoints and pickle caches are omitted from this file index.',
            'Credentials, environment files, personal agent instructions, manuscript author information and Git author metadata are not included in the new documentation.',
            'Legacy parser/time and scale-sensitivity metric tables are explicitly not relabelled as v2 reanalyses.'])
    write_json('inventory_summary.json',summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
