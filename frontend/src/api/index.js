import axios from "axios";

// 统一 axios 实例：baseURL 走 /api，开发环境由 vite 代理到后端 8000 端口。
const http = axios.create({ baseURL: "/api", timeout: 8000 });

// ---------- 会话存取（localStorage） ----------
const SESSION_KEY = "sla_session";

export function getSession() {
  try {
    return JSON.parse(localStorage.getItem(SESSION_KEY)) || null;
  } catch {
    return null;
  }
}

export function setSession(session) {
  localStorage.setItem(SESSION_KEY, JSON.stringify(session));
}

export function clearSession() {
  localStorage.removeItem(SESSION_KEY);
}

// ---------- 请求拦截：统一携带 token ----------
http.interceptors.request.use((cfg) => {
  const session = getSession();
  if (session?.token) {
    cfg.headers.Authorization = `Bearer ${session.token}`;
  }
  return cfg;
});

// ---------- 响应拦截：统一解包与错误处理 ----------
http.interceptors.response.use(
  (resp) => resp.data,
  (error) => {
    const status = error.response?.status;
    const isTimeout = error.code === "ECONNABORTED" || /timeout/i.test(error.message || "");
    const message =
      error.response?.data?.message ||
      error.response?.data?.detail ||
      (status
        ? `请求失败（${status}）`
        : isTimeout
        ? "后端正在预热模型，请稍后重试"
        : "网络异常，请确认后端已启动");
    if (status === 401) {
      // token 失效或未登录：清空会话并回到登录页
      clearSession();
      if (window.location.pathname !== "/login") {
        window.location.href = "/login";
      }
    }
    return Promise.reject(new Error(message));
  }
);

// ---------- 鉴权 ----------
export const login = (data) => http.post("/auth/login", data);
export const getMe = () => http.get("/auth/me");
export const health = () => http.get("/health");

// ---------- 学生端 ----------
export const getProfile = (sid) => http.get(`/student/profile/${sid}`);
export const getRecommend = (sid, topK = 10) =>
  http.get(`/student/recommend/${sid}`, { params: { top_k: topK } });
export const submitAnswer = (data) => http.post("/student/answer", data);

// ---------- 教师端 ----------
export const classOverview = (cid) => http.get(`/teacher/class/${cid}`);
export const studentDiagnosis = (sid) => http.get(`/teacher/student/${sid}`);
export const intervention = (sid) => http.get(`/teacher/intervention/${sid}`);

// ---------- 管理者端 ----------
// 聚合接口首次计算（缓存未预热时）可能超过 10s，单独放宽超时
const AGG_TIMEOUT = 30000;
export const riskDashboard = () => http.get("/admin/dashboard", { timeout: AGG_TIMEOUT });
export const groupAnalysis = () => http.get("/admin/groups", { timeout: AGG_TIMEOUT });
export const statReport = () => http.get("/admin/report", { timeout: AGG_TIMEOUT });

export default http;