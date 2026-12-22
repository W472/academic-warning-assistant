<template>
  <header class="page-header">
    <div class="brand">高校智能学习助手</div>
    <nav class="nav">
      <router-link v-for="item in navs" :key="item.path" :to="item.path"
                   :class="{ active: isActive(item.path) }">
        {{ item.label }}
      </router-link>
    </nav>
    <div class="user">
      <span class="role-tag">{{ roleLabel }}</span>
      <span class="name">{{ session?.name || session?.username }}</span>
      <button class="logout" @click="onLogout">退出</button>
    </div>
  </header>
</template>

<script setup>
import { computed } from "vue";
import { useRoute, useRouter } from "vue-router";
import { getSession, clearSession } from "../api";

// 共享页头：按角色显示导航与用户信息，退出登录清空会话。
const route = useRoute();
const router = useRouter();
const session = getSession();

const navMap = {
  student: [
    { path: "/student", label: "学习画像" },
    { path: "/student/recommend", label: "个性化推题" },
  ],
  teacher: [{ path: "/teacher", label: "班级学情" }],
  admin: [
    { path: "/admin", label: "风险大盘" },
    { path: "/admin/groups", label: "群体分析" },
  ],
};
const roleLabels = { student: "学生", teacher: "教师", admin: "管理者" };

const navs = computed(() => navMap[session?.role] || []);
const roleLabel = computed(() => roleLabels[session?.role] || "");

function isActive(path) {
  if (path === "/teacher") return route.path.startsWith("/teacher");
  if (path === "/student") return route.path === "/student";
  if (path === "/admin") return route.path === "/admin";
  return route.path.startsWith(path);
}

function onLogout() {
  clearSession();
  router.push("/login");
}
</script>

<style scoped>
.page-header {
  display: flex; align-items: center; gap: 24px; padding: 0 24px; height: 56px;
  background: #fff; border-bottom: 1px solid #e8eaf0; position: sticky; top: 0; z-index: 10;
}
.brand { font-weight: 700; color: #2d6cff; font-size: 16px; white-space: nowrap; }
.nav { display: flex; gap: 4px; flex: 1; }
.nav a {
  padding: 6px 14px; border-radius: 6px; text-decoration: none;
  color: #5e6d82; font-size: 14px;
}
.nav a.active { background: #eef3ff; color: #2d6cff; font-weight: 600; }
.user { display: flex; align-items: center; gap: 10px; font-size: 13px; color: #5e6d82; }
.role-tag { background: #eef3ff; color: #2d6cff; padding: 2px 8px; border-radius: 10px; font-size: 12px; }
.logout {
  border: 1px solid #dcdfe6; background: #fff; color: #5e6d82;
  padding: 4px 12px; border-radius: 6px; cursor: pointer; font-size: 13px;
}
.logout:hover { color: #f56c6c; border-color: #f56c6c; }
</style>