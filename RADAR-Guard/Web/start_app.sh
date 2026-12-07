#!/usr/bin/env bash

export ATTACKVLM_PAIRING_JSON='/workspace/projects/couser/AttackVLM_Official_Reproduction/formal_tests/paper_coco1000_v1/formal1000/sd14_target_1000_pairing.json'
export ATTACKVLM_BUNDLE='/workspace/projects/couser/BLIP_Integration_20261019'
export ATTACKVLM_PYTHON='/workspace/projects/couser/environments/attackvlm/bin/python'
export ATTACKVLM_RESULTS='/workspace/Web/attackvlm_results'
export ATTACKVLM_DEPLOYMENT_MODEL='/workspace/AttackVLM_Deployment_Models/natural/deployment.joblib'

cd /workspace/Web
exec /workspace/.venv/bin/python app.py
