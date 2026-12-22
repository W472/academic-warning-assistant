import { createRouter, createWebHistory } from "vue-router";
import { getSession } from "../api";

// 路由对应三端：学生端 / 教师端 / 管理者端。meta.role 用于角色守卫。
const routes = [
  { path: "/", redirect: "/login" },
  { path: "/login", component: () => import("../views/Login.vue") },
  {
    path: "/student",
    component: () => import("../views/student/StudentDashboard.vue"),
    meta: { role: "student" },
  },
  {
    path: "/student/recommend",
    component: () => import("../views/student/Recommend.vue"),
    meta: { role: "student" },
  },
  {
    path: "/teacher",
    component: () => import("../views/teacher/ClassOverview.vue"),
    meta: { role: "teacher" },
  },
  {
    path: "/teacher/diagnosis/:id",
    component: () => import("../views/teacher/StudentDiagnosis.vue"),
    meta: { role: "teacher" },
  },
  {
    path: "/admin",
    component: () => import("../views/admin/RiskDashboard.vue"),
    meta: { role: "admin" },
  },
  {
    path: "/admin/groups",
    component: () => import("../views/admin/GroupAnalysis.vue"),
    meta: { role: "admin" },
  },
  { path: "/:pathMatch(.*)*", redirect: "/login" },
];

const router = createRouter({ history: createWebHistory(), routes });

// 角色路由守卫：未登录跳转登录页；角色不符跳回本端首页。
const homeByRole = { student: "/student", teacher: "/teacher", admin: "/admin" };

router.beforeEach((to) => {
  const session = getSession();
  if (to.path === "/login") {
    // 已登录则直接进入对应端
    if (session?.token && session?.role) return homeByRole[session.role];
    return true;
  }
  if (!session?.token) return "/login";
  const required = to.meta?.role;
  if (required && session.role !== required) {
    return homeByRole[session.role] || "/login";
  }
  return true;
});

export default router;