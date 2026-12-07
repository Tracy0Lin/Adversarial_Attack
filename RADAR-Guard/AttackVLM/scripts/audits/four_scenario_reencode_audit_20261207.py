#!/usr/bin/env python3
"""One-shot saved-caption re-encoding audit on the original AttackVLM GPU host."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

release = Path('/workspace/projects/couser/RADAR_Guard_GitHub_Staging_20261125/upload_ready/AttackVLM')
original = Path('/workspace/projects/couser/AttackVLM_Official_Reproduction')
smoke = Path('/home/couser/AttackVLM_gpu_smoke')
checkpoint = Path.home() / '.cache/clip/ViT-B-32.pt'
sys.path.insert(0, str(smoke))
sys.path.insert(0, str(release / 'runtime/blip'))
from extract_cross_model_features import read_captions
from score_cross_model_batch import read_features, verified_deployment, score

cases = [
    ('git', 'natural', 'paper_git_large_coco1000_v1/formal1000_v1/defense/captions/21captions_1000pairs.json',
     'git/natural/defense/features/angular_features_1000pairs.json', 'git_formal_full'),
    ('vitgpt2', 'natural', 'paper_vitgpt2_coco1000_v1/formal1000_v1/defense/captions/21captions_1000pairs.json',
     'vitgpt2/natural/defense/features/angular_features_1000pairs.json', 'vitgpt2_formal_full'),
    ('git', 'stress', 'attackvlm_three_scenarios_v1/git_large_coco/experiment2_stress/tcvad/stage1/captions/git_large_coco_21captions_1000pairs.json',
     'git/stress/tcvad/stage1/features/git_large_coco_clip_vitb32_angular_features_experiment2_1000pairs.json', 'git_stress_formal_full'),
    ('vitgpt2', 'stress', 'attackvlm_three_scenarios_v1/vitgpt2/experiment2_stress/tcvad/stage1/captions/vitgpt2_21captions_experiment2_1000pairs.json',
     'vitgpt2/stress/tcvad/stage1/features/vitgpt2_clip_vitb32_angular_features_experiment2_1000pairs.json', 'vitgpt2_stress_formal_full'),
]


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def key(row):
    return (str(row['image_id']), row['record_label'])


print('Preflight: all four caption files, saved features and deployment artifacts', flush=True)
prepared = []
if not checkpoint.is_file():
    raise SystemExit('Missing local CLIP checkpoint')
for model, scenario, caption_rel, feature_rel, folder in cases:
    captions = original / 'formal_tests' / caption_rel
    saved = release / 'results' / feature_rel
    deployed = release / 'models' / model / scenario / 'deployment.joblib'
    result = smoke / folder / 'features/angular_features_1000pairs.json'
    if not captions.is_file() or not saved.is_file():
        raise SystemExit('Missing caption or saved feature file: ' + model + '/' + scenario)
    read_captions(captions, model, 1000)
    read_features(saved, model, 1000)
    detector = verified_deployment(deployed, model, scenario)
    if result.is_file():
        meta = json.loads(result.read_text(encoding='utf-8'))
        if meta.get('caption_source') != str(captions):
            raise SystemExit('Existing output uses different captions: ' + str(result))
        read_features(result, model, 1000)
    prepared.append((model, scenario, captions, saved, deployed, result, detector))
    print('Preflight OK:', model, scenario, flush=True)

env = os.environ.copy()
env['HF_HUB_OFFLINE'] = '1'
env['TRANSFORMERS_OFFLINE'] = '1'
for model, scenario, captions, saved, deployed, result, detector in prepared:
    if result.is_file():
        print('Existing features validated:', model, scenario, flush=True)
        continue
    print('Re-encoding:', model, scenario, flush=True)
    subprocess.run([
        sys.executable, '-u', str(smoke / 'extract_cross_model_features.py'),
        '--model', model, '--captions', str(captions), '--output-root', str(result.parents[1]),
        '--count', '1000', '--device', 'cuda', '--clip-checkpoint', str(checkpoint),
    ], env=env, check=True)

import sklearn
import torch

report = {
    'scope': 'Saved 1000-pair captions re-encoded; no new image caption inference, repair or independent test',
    'environment': {'python': sys.version.split()[0], 'torch': torch.__version__,
                    'sklearn': sklearn.__version__, 'numpy': np.__version__,
                    'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
    'cases': {},
}
names = ('d_center', 'd_iqr', 'd_tail', 'd_q95')
groups = ('features_all', 'features_rotation', 'features_resize')
all_exact = True
for model, scenario, captions, saved, deployed, result, detector in prepared:
    old_records, old_vectors = read_features(saved, model, 1000)
    new_records, new_vectors = read_features(result, model, 1000)
    old = {key(row): row for row in old_records}
    new = {key(row): row for row in new_records}
    if old.keys() != new.keys():
        raise RuntimeError('Pair keys differ: ' + model + '/' + scenario)
    errors = {
        k: max(abs(old[k][group]['features'][name] - new[k][group]['features'][name])
               for group in groups for name in names)
        for k in old
    }
    old_scored, _ = score(old_records, old_vectors, detector)
    new_scored, counts = score(new_records, new_vectors, detector)
    a, b = ({key(row): row for row in records} for records in (old_scored, new_scored))
    flips = [k for k in a if a[k]['action'] != b[k]['action']]
    changed = sum(error != 0 for error in errors.values())
    risk_delta = max(abs(a[k]['risk_score'] - b[k]['risk_score']) for k in a)
    item = {'records': len(old), 'captions_sha256': digest(captions),
            'saved_features_sha256': digest(saved), 'reencoded_features_sha256': digest(result),
            'deployment_model_sha256': digest(deployed), 'max_feature_absolute_difference': max(errors.values()),
            'records_with_feature_difference': changed, 'max_deployment_risk_difference': risk_delta,
            'deployment_action_changes': len(flips), 'first_action_changes': [list(k) for k in flips[:10]],
            'reencoded_deployment_risk_counts': counts,
            'deployment_scores_are_oof_metrics': False, 'second_stage_repair_performed': False}
    report['cases'][model + '/' + scenario] = item
    print(model, scenario, 'records', item['records'], 'feature_max', item['max_feature_absolute_difference'],
          'changed_records', changed, 'risk_max', risk_delta, 'route_changes', len(flips), flush=True)
    all_exact &= changed == 0 and len(flips) == 0 and risk_delta == 0

report['all_four_saved_caption_reencodings_exact'] = all_exact
out = smoke / 'four_scenario_saved_caption_audit.json'
temporary = out.with_name(out.name + '.tmp')
temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
temporary.replace(out)
print('Audit JSON:', out, flush=True)
print('ATTACKVLM_SAVED_CAPTION_REENCODE_EXACT' if all_exact else 'ATTACKVLM_SAVED_CAPTION_REENCODE_DIFFERENCES', flush=True)
