#!/usr/bin/env bash
# Calls a running API and fails if any endpoint misbehaves. Used in CI against the Docker container.
set -euo pipefail
URL="${1:-http://localhost:8000}"

for i in $(seq 1 30); do
  curl -sf "$URL/health" > /dev/null && break
  sleep 1
done

echo "GET /health";     curl -sf "$URL/health"; echo
echo "GET /model/info"; curl -sf "$URL/model/info" | python3 -c "import sys,json; d=json.load(sys.stdin); print('selected model:', d['selected_model'])"

echo "POST /predict"
OUT=$(curl -sf -X POST "$URL/predict" -H 'Content-Type: application/json' -d '{"alcohol":12.37,"malic_acid":0.94,"ash":1.36,"alcalinity_of_ash":10.6,"magnesium":88,"total_phenols":1.98,"flavanoids":0.57,"nonflavanoid_phenols":0.28,"proanthocyanins":0.42,"color_intensity":1.95,"hue":1.05,"od280_od315_of_diluted_wines":1.82,"proline":520}')
echo "$OUT"
echo "$OUT" | grep -q '"cultivar":"cultivar_1"'

echo "POST /predict with bad input"
CODE=$(curl -s -o /dev/null -w "%{http_code}" -X POST "$URL/predict" -H 'Content-Type: application/json' -d '{"alcohol":-1}')
echo "status $CODE"; test "$CODE" = "422"

echo "GET /metrics"; curl -sf "$URL/metrics"; echo
echo "smoke test passed"
