import type { AnimationData, Home, Lab, Results, SchedulersResponse, Setup, SimIn, SimOut } from "./types";

async function check<T>(r: Response): Promise<T> {
  if (!r.ok) {
    const body = await r.json().catch(() => null);
    const detail = body?.detail;
    throw new Error(typeof detail === "string" ? detail : Array.isArray(detail) ? detail.map((d) => d.msg).join("; ") : r.statusText);
  }
  return r.json() as Promise<T>;
}

export const getHome = () => fetch("/api/home").then((r) => check<Home>(r));
export const getSetup = () => fetch("/api/setup").then((r) => check<Setup>(r));
export const getLab = () => fetch("/api/lab").then((r) => check<Lab>(r));
export const getResults = () => fetch("/api/results").then((r) => check<Results>(r));
export const getSchedulers = (upper = false) => {
  const flag = upper ? 1 : 0;
  return fetch(`/api/schedulers?upper=${flag}`).then((r) => check<SchedulersResponse>(r));
};
export const comparePolicies = (a: string, b: string) =>
  fetch(`/api/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`).then((r) => check<AnimationData>(r));
export const replayLab = (seed: number, policies: string[]) =>
  fetch(`/api/replay?seed=${seed}&policies=${encodeURIComponent(policies.join(","))}`).then((r) => check<AnimationData>(r));
export const simulate = (body: SimIn) =>
  fetch("/api/simulate", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .then((r) => check<SimOut>(r));
