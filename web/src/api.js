import axios from "axios";

const client = axios.create({ baseURL: "", timeout: 300000 });

export async function getModels() {
  const { data } = await client.get("/api/models");
  return data;
}

export async function predict(file, detector, ocr) {
  const form = new FormData();
  form.append("file", file);
  form.append("detector", detector);
  form.append("ocr", ocr);
  const { data } = await client.post("/api/predict", form);
  return data;
}

export async function compare(file) {
  const form = new FormData();
  form.append("file", file);
  const { data } = await client.post("/api/compare", form);
  return data;
}

export async function batchPredict(file, detector, ocr) {
  const form = new FormData();
  form.append("file", file);
  form.append("detector", detector);
  form.append("ocr", ocr);
  const { data } = await client.post("/api/batch", form);
  return data;
}

export async function getHistory(limit = 100, filters = {}) {
  const params = { limit, ...filters };
  const { data } = await client.get("/api/history", { params });
  return data;
}

export async function getSamples() {
  const { data } = await client.get("/api/samples");
  return data;
}

export async function deleteHistory(id) {
  const { data } = await client.delete(`/api/history/${id}`);
  return data;
}
