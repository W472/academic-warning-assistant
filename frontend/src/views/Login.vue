<template>
  <div class="login-wrap">
    <div class="login-card">
      <h2>高校智能学习助手</h2>
      <p class="sub">SimpleKT 知识追踪 · LightGBM 学业预警</p>
      <select v-model="role">
        <option value="student">学生</option>
        <option value="teacher">教师</option>
        <option value="admin">管理者</option>
      </select>
      <input v-model="username" placeholder="账号" @keyup.enter="onLogin" />
      <input v-model="password" type="password" placeholder="密码" @keyup.enter="onLogin" />
      <button :disabled="loading" @click="onLogin">
        {{ loading ? "登录中..." : "登录" }}
      </button>
      <p v-if="error" class="error">{{ error }}</p>
      <p class="hint">
        演示账号：学生 stu001 / 教师 teacher01 / 管理者 admin01，密码 123456
      </p>
    </div>
  </div>
</template>

<script setup>
import { ref } from "vue";
import { useRouter } from "vue-router";
import { login, setSession } from "../api";

const router = useRouter();
const role = ref("student");
const username = ref("stu001");
const password = ref("123456");
const loading = ref(false);
const error = ref("");

async function onLogin() {
  if (!username.value || !password.value) {
    error.value = "请输入账号与密码";
    return;
  }
  loading.value = true;
  error.value = "";
  try {
    const data = await login({
      username: username.value.trim(),
      password: password.value,
      role: role.value,
    });
    setSession(data);
    const rolePath = { student: "/student", teacher: "/teacher", admin: "/admin" };
    router.push(rolePath[data.role]);
  } catch (e) {
    error.value = e.message || "登录失败";
  } finally {
    loading.value = false;
  }
}
</script>

<style scoped>
.login-wrap {
  display: flex; height: 100vh; align-items: center; justify-content: center;
  background: linear-gradient(135deg, #eef3ff 0%, #f5f6fa 100%);
}
.login-card { background: #fff; padding: 36px 32px; border-radius: 12px; width: 320px; box-shadow: 0 8px 30px rgba(45, 108, 255, 0.12); }
.login-card h2 { text-align: center; margin: 0 0 4px; color: #1f2d3d; }
.sub { text-align: center; color: #8492a6; font-size: 12px; margin: 0 0 16px; }
.login-card input, .login-card select {
  width: 100%; margin: 8px 0; padding: 10px; box-sizing: border-box;
  border: 1px solid #dcdfe6; border-radius: 6px; font-size: 14px;
}
.login-card button {
  width: 100%; padding: 10px; margin-top: 8px; background: #2d6cff; color: #fff;
  border: none; border-radius: 6px; font-size: 15px; cursor: pointer;
}
.login-card button:disabled { opacity: 0.6; cursor: not-allowed; }
.error { color: #f56c6c; font-size: 13px; margin: 10px 0 0; }
.hint { color: #8492a6; font-size: 12px; margin: 14px 0 0; line-height: 1.6; }
</style>