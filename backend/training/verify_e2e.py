# -*- coding: utf-8 -*-
# 端到端联调验证脚本：登录 -> 画像 -> 推荐 -> 作答回流 -> 教师诊断/SHAP ->
# 班级概览 -> 管理端大盘/群体/报表，并校验单条推理 <= 50ms。
# 用法：先启动后端（uvicorn backend.main:app）与前端（npm run dev），再运行
#   python -m backend.training.verify_e2e
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

BASE = "http://127.0.0.1:8000"
FRONT = "http://127.0.0.1:5173"
PASSWORD = "123456"


def call(method: str, path: str, token: str | None = None, body: dict | None = None,
         base: str = BASE):
    url = base + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    ms = (time.perf_counter() - t0) * 1000
    return payload, ms


def login(username: str, role: str) -> str:
    payload, _ = call("POST", "/api/auth/login",
                      body={"username": username, "password": PASSWORD, "role": role})
    assert payload.get("token"), "登录未返回 token"
    assert payload.get("role") == role
    return payload["token"]


def main():
    results = []

    def check(name, payload, ms, keys):
        missing = [k for k in keys if k not in payload]
        ok = not missing
        results.append((name, ms, ok, missing))
        print(f"[{'OK' if ok else 'FAIL'}] {name:<28} {ms:7.1f}ms"
              + (f"  缺失字段: {missing}" if missing else ""))
        return payload

    # 0. 健康检查（后端直连 + 前端代理）
    health, ms = call("GET", "/api/health")
    check("health(后端)", health, ms, ["status", "model_mode"])
    print("     模型模式:", health["model_mode"])
    try:
        proxy, ms = call("GET", "/api/health", base=FRONT)
        check("health(前端代理)", proxy, ms, ["status"])
    except urllib.error.URLError as exc:
        print(f"[WARN] 前端代理不可用（前端未启动？）: {exc}")

    # 1. 三端登录
    stu_token = login("stu001", "student")
    tea_token = login("teacher01", "teacher")
    adm_token = login("admin01", "admin")
    print("[OK] 三端登录成功（student/teacher/admin）")

    # 2. 学生端：画像 / 推荐 / 作答回流
    profile, ms = call("GET", "/api/student/profile/stu001", stu_token)
    check("学生画像", profile, ms, ["mastery", "confidence", "weak_kps", "trend"])
    rec, ms = call("GET", "/api/student/recommend/stu001?top_k=8", stu_token)
    check("推荐题目", rec, ms, ["items", "weak_kps"])
    assert rec["items"], "推荐列表为空"
    first = rec["items"][0]
    answer_body = {"question_id": first["question_id"],
                   "knowledge_point": first["knowledge_point"],
                   "correct": 1, "duration_sec": 35.0,
                   # 模拟前端 new Date().toISOString() 的带时区 UTC 时间，
                   # 回归验证与历史 naive 时间戳混用时不会报错
                   "submitted_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")}
    ans, ms = call("POST", "/api/student/answer", stu_token, answer_body)
    check("作答回流", ans, ms, ["mastery", "risk_proba", "risk_level", "inference_ms"])
    infer_ms = ans.get("inference_ms", 999)
    ok = infer_ms <= 50
    results.append(("单条推理<=50ms", infer_ms, ok, []))
    print(f"[{'OK' if ok else 'FAIL'}] 单条推理耗时 {infer_ms:.2f}ms (预算 50ms)")

    # 3. 教师端：班级概览 / 个体诊断（SHAP）/ 干预建议
    cls, ms = call("GET", "/api/teacher/class/class01", tea_token)
    check("班级概览", cls, ms, ["risk_students", "kp_weakness", "level_distribution"])
    diag, ms = call("GET", "/api/teacher/student/stu001", tea_token)
    check("个体诊断", diag, ms, ["mastery", "risk_level", "shap", "features"])
    assert diag["shap"], "SHAP 归因为空"
    print("     SHAP 来源:", diag.get("shap_source"), "| Top 因素:",
          [(s["feature"], round(s["shap_value"], 3)) for s in diag["shap"][:3]])
    itv, ms = call("GET", "/api/teacher/intervention/stu001", tea_token)
    check("干预建议", itv, ms, ["suggestions", "summary"])

    # 4. 管理者端：风险大盘 / 群体分析 / 统计报表
    dash, ms = call("GET", "/api/admin/dashboard", adm_token)
    check("风险大盘", dash, ms, ["level_distribution", "majority_compare", "trend"])
    groups, ms = call("GET", "/api/admin/groups", adm_token)
    check("群体分析", groups, ms, ["groups", "feature_labels"])
    report, ms = call("GET", "/api/admin/report", adm_token)
    check("统计报表", report, ms, ["summary"])

    # 5. 鉴权负例：无 token / 错误角色
    try:
        call("GET", "/api/student/profile/stu001")
        print("[FAIL] 无 token 访问未被拦截")
        results.append(("无token拦截", 0, False, []))
    except urllib.error.HTTPError as exc:
        ok = exc.code in (401, 403)
        results.append(("无token拦截", 0, ok, []))
        print(f"[{'OK' if ok else 'FAIL'}] 无 token 访问返回 {exc.code}")

    failed = [r for r in results if not r[2]]
    print("\n===== 验证汇总 =====")
    print(f"共 {len(results)} 项，通过 {len(results) - len(failed)} 项，失败 {len(failed)} 项")
    if failed:
        for name, ms, _, missing in failed:
            print(f"  失败: {name} {missing}")
        raise SystemExit(1)
    print("端到端链路全部通过。")


if __name__ == "__main__":
    main()