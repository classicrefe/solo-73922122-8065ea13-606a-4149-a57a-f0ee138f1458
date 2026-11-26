#!/usr/bin/env bash
# Directly runnable guide-order check-in requests for the museum API.
#
# Usage:
#   bash scripts/try_checkins.sh                 # defaults to http://127.0.0.1:8000
#   API_BASE_URL=http://127.0.0.1:8011 bash scripts/try_checkins.sh
#
# The script resets to the demo map, issues GD-0001, checks in, tries a stale
# earlier report (expected 409), applies a cleaning closure and shows the
# rerouted route, then completes the order. It only needs curl.

set -u

BASE_URL="${API_BASE_URL:-${1:-http://127.0.0.1:8000}}"
JSON="Content-Type: application/json"

line() { printf '\n\033[1;36m%s\033[0m\n' "$1"; }

line "0. 健康检查 GET /health"
curl -sS "$BASE_URL/health"; echo

line "1. 重置并写入演示地图 POST /api/demo/seed"
curl -sS -X POST "$BASE_URL/api/demo/seed" | head -c 400; echo

line "2. 发引导单（南入口 -> 北展厅，期限 35 分）"
curl -sS -X POST "$BASE_URL/api/guide-orders" \
  -H "$JSON" \
  -d '{
        "start_point_id": "south_gate",
        "departure_minute": 0,
        "destination_point_id": "north_hall",
        "deadline_minute": 35,
        "tourist_name": "试跑馆员"
      }' | head -c 600; echo

line "3. 【报到请求】中央大厅 8 分报到"
echo "curl -i -X POST $BASE_URL/api/guide-orders/GD-0001/check-ins \\"
echo "  -H 'Content-Type: application/json' \\"
echo "  -d '{\"point_id\":\"central_hall\",\"minute\":8,\"reporter\":\"馆员甲\"}'"
curl -sS -i -X POST "$BASE_URL/api/guide-orders/GD-0001/check-ins" \
  -H "$JSON" \
  -d '{"point_id":"central_hall","minute":8,"reporter":"馆员甲"}' | head -20

line "4. 查单：最新报到 + 当前路线 + 历史是同一次更新"
curl -sS "$BASE_URL/api/guide-orders/GD-0001" \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); print(json.dumps({"latest_report":d["latest_report"],"route_start":(d["current_route"] or {}).get("start_minute"),"arrival":(d["current_route"] or {}).get("arrival_minute"),"segments":[s["passage_id"] for s in (d["current_route"] or {}).get("segments",[])],"history":[(h["event"],h["minute"]) for h in d["route_history"]]}, ensure_ascii=False, indent=2))' \
  2>/dev/null || curl -sS "$BASE_URL/api/guide-orders/GD-0001"; echo

line "5. 较早的 7 分报到此时须退回（期望 HTTP 409, code=stale_check_in）"
curl -sS -w '\nHTTP %{http_code}\n' -X POST "$BASE_URL/api/guide-orders/GD-0001/check-ins" \
  -H "$JSON" \
  -d '{"point_id":"central_hall","minute":7,"reporter":"迟到的较早报到"}'

line "6. 清洁封路 central_north 8-30（有东连廊替代，期望生效并改线）"
curl -sS -w '\nHTTP %{http_code}\n' -X POST "$BASE_URL/api/closures" \
  -H "$JSON" \
  -d '{"passage_id":"central_north","start_minute":8,"end_minute":30,"reason":"清洁"}' \
  | head -c 800; echo

line "7. 查新路线 GET /api/guide-orders/GD-0001/route"
curl -sS "$BASE_URL/api/guide-orders/GD-0001/route" \
  | python3 -c 'import json,sys; d=json.load(sys.stdin); r=d["route"]; print("arrival:",r["arrival_minute"]); print("segments:",[(s["passage_id"],s["departure_minute"],s["arrival_minute"]) for s in r["segments"]])' \
  2>/dev/null || curl -sS "$BASE_URL/api/guide-orders/GD-0001/route"; echo

line "8. 终点 22 分报到并结单"
curl -sS -w '\nHTTP %{http_code}\n' -X POST "$BASE_URL/api/guide-orders/GD-0001/check-ins" \
  -H "$JSON" \
  -d '{"point_id":"north_hall","minute":22,"reporter":"馆员甲"}' \
  | head -c 400

echo
line "完成。并发报到/封路交错/重置重用单号的确定性自测：python3 -m pytest tests/test_concurrency.py -v"
