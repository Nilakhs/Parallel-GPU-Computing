import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { vi } from "vitest";
import compareFix from "../fixtures/compare.json";
import homeFix from "../fixtures/home.json";
import labFix from "../fixtures/lab.json";
import replayFix from "../fixtures/replay.json";
import schedFix from "../fixtures/schedulers.json";
import schedUpperFix from "../fixtures/schedulers_upper.json";
import type { AnimationData, Home, Lab, SchedulersResponse } from "../types";

const plotly = vi.hoisted(() => ({ react: vi.fn(() => Promise.resolve()), purge: vi.fn() }));
vi.mock("plotly.js-dist-min", () => ({ default: plotly }));

const api = vi.hoisted(() => ({
  getHome: vi.fn(),
  getResults: vi.fn(),
  getSchedulers: vi.fn(),
  comparePolicies: vi.fn(),
  replayLab: vi.fn(),
  getSetup: vi.fn(),
  simulate: vi.fn(),
  getLab: vi.fn(),
}));
vi.mock("../api", () => api);

import {
  HoldToConfirmButton,
  LiquidHeartButton,
  OriginMenu,
  ProgressActionButton,
  SearchExpand,
} from "../components/interactions";
import Industry from "./Industry";
import Overview from "./Overview";
import Policies from "./Policies";
import ResultsPage from "./Results";

beforeEach(() => {
  api.getHome.mockReset().mockResolvedValue(homeFix as unknown as Home);
  api.getResults.mockReset().mockResolvedValue({
    home: homeFix as unknown as Home,
    lab: labFix as unknown as Lab,
  });
  api.getSchedulers.mockReset().mockImplementation((upper?: boolean) =>
    Promise.resolve((upper ? schedUpperFix : schedFix) as unknown as SchedulersResponse),
  );
  api.comparePolicies.mockReset().mockResolvedValue(compareFix as unknown as AnimationData);
  api.replayLab.mockReset().mockResolvedValue(replayFix as unknown as AnimationData);
});

test("Overview_renders_verified_highlights_and_section_links", async () => {
  render(
    <MemoryRouter>
      <Overview />
    </MemoryRouter>,
  );
  expect(await screen.findByRole("heading", { level: 1, name: homeFix.title })).toBeInTheDocument();
  expect(screen.getByText(/10 of 10 seeds/i)).toBeInTheDocument();
  expect(screen.getByText(/4 of 4 test months/i)).toBeInTheDocument();
  expect(screen.getByRole("link", { name: /Explore Policy Animations/i })).toHaveAttribute("href", "/policies");
  expect(screen.getByRole("link", { name: /Launch GPU Simulator/i })).toHaveAttribute("href", "/simulator");
  await waitFor(() => expect(api.getHome).toHaveBeenCalledTimes(1));
});

test("Policies_steps_through_policies_toggles_upper_bound_and_compares", async () => {
  render(
    <MemoryRouter>
      <Policies />
    </MemoryRouter>,
  );
  expect(await screen.findByRole("heading", { level: 1, name: schedFix.title })).toBeInTheDocument();

  const clock = screen.getByTestId("policy-clock");
  expect(clock).toHaveTextContent("t = 0 s");
  fireEvent.click(screen.getByRole("button", { name: "Next" }));
  expect(clock).toHaveTextContent("t = 2 s");
  fireEvent.click(screen.getByRole("button", { name: "Previous" }));
  expect(clock).toHaveTextContent("t = 0 s");

  // Switch to PBF tab
  fireEvent.click(screen.getByRole("tab", { name: "PBF (ours)" }));
  expect(screen.getByText(/Smallest predicted GPU-time first/i)).toBeInTheDocument();

  // Toggle Upper bound
  fireEvent.click(screen.getByRole("checkbox"));
  await waitFor(() => expect(api.getSchedulers).toHaveBeenCalledWith(true));

  // Switch to Compare tab
  fireEvent.click(screen.getByRole("tab", { name: "Compare" }));
  await waitFor(() => expect(api.comparePolicies).toHaveBeenCalledWith("fifo", "pbf"));
  expect(await screen.findByText(/Side-by-Side Policy Comparison/i)).toBeInTheDocument();
});

test("Results_renders_fair_lab_replay_helios_e5_validation_and_claims", async () => {
  const { container } = render(
    <MemoryRouter>
      <ResultsPage />
    </MemoryRouter>,
  );
  expect(await screen.findByRole("heading", { level: 1, name: labFix.title })).toBeInTheDocument();
  await waitFor(() => expect(api.replayLab).toHaveBeenCalled());

  // Dark-cosmic animated chart with metric switchers (no white Plotly .chart-surface)
  expect(container.querySelector(".chart-surface")).toBeNull();
  expect(screen.getAllByRole("img").length).toBeGreaterThanOrEqual(1);
  const avgJctBtn = screen.getByRole("button", { name: /Avg JCT/i });
  const maxWaitBtn = screen.getByRole("button", { name: /Max Wait/i });
  expect(avgJctBtn).toBeInTheDocument();
  expect(maxWaitBtn).toBeInTheDocument();
  fireEvent.click(maxWaitBtn);
  expect(screen.getAllByRole("img").length).toBeGreaterThanOrEqual(1);

  fireEvent.click(screen.getByRole("tab", { name: /Helios Replay/i }));
  expect(screen.getByText(/14,003/)).toBeInTheDocument();
  expect(screen.getByText(/script not saved; cannot be re-run/i)).toBeInTheDocument();

  fireEvent.click(screen.getByRole("tab", { name: /Scale & Fragmentation/i }));
  expect(screen.getByText(/343.39/)).toBeInTheDocument();

  fireEvent.click(screen.getByRole("tab", { name: /Validation/i }));
  expect(screen.getByText(/13.5%/)).toBeInTheDocument();
  expect(screen.getAllByText(/6.4%/).length).toBeGreaterThanOrEqual(1);

  fireEvent.click(screen.getByRole("tab", { name: /Claims & Limits/i }));
  expect(screen.getByText(/What Cannot Be Claimed/i)).toBeInTheDocument();
});

test("Industry_distinguishes_kueue_volcano_slurm_and_filters_papers", async () => {
  const { container } = render(
    <MemoryRouter>
      <Industry />
    </MemoryRouter>,
  );
  expect(screen.getByRole("heading", { level: 1, name: /Industry Context/i })).toBeInTheDocument();
  expect(container.querySelector(".hero-callout")).toHaveTextContent(/Survey gap/i);
  expect(screen.getByRole("heading", { level: 2, name: /Kubernetes Kueue/i })).toBeInTheDocument();
  expect(screen.getByRole("heading", { level: 2, name: /Slurm Workload Manager/i })).toBeInTheDocument();
  expect(screen.getByRole("heading", { level: 2, name: /Volcano/i })).toBeInTheDocument();
  expect(screen.getByRole("heading", { level: 2, name: /YARN-CS/i })).toBeInTheDocument();
  expect(screen.getByText(/Documented Survey Gap/i)).toBeInTheDocument();

  const gapLists = container.querySelectorAll("ul.gap-list");
  expect(gapLists.length).toBe(4);
  expect(container.querySelectorAll(".limits").length).toBe(0);
  expect(screen.getByText(/No cohort borrowing or cross-team resource sharing/i).closest("ul")).toHaveClass("gap-list");
  expect(container.querySelectorAll("footer.cite-footer").length).toBe(4);
  expect(container.querySelectorAll("hr.industry-divider").length).toBeGreaterThanOrEqual(4);

  const search = screen.getByPlaceholderText(/Filter papers/i);
  fireEvent.change(search, { target: { value: "Blox" } });
  expect(screen.getByText("Blox")).toBeInTheDocument();
  expect(screen.queryByText("Pollux")).not.toBeInTheDocument();

  fireEvent.change(search, { target: { value: "Pollux" } });
  expect(screen.getByText("Pollux")).toBeInTheDocument();
  expect(screen.queryByText("Blox")).not.toBeInTheDocument();
});

test("Advanced_interactions_work_accessibly", async () => {
  const onConfirm = vi.fn();
  const onMenuSelect = vi.fn();
  const onNav = vi.fn();

  render(
    <MemoryRouter>
      <Routes>
        <Route
          path="/"
          element={
            <div>
              <HoldToConfirmButton label="Clear queue" onConfirm={onConfirm} />
              <ProgressActionButton busy={true} label="Simulate" />
              <OriginMenu
                triggerLabel="Templates"
                items={[{ id: "t1", label: "Preset One", onSelect: onMenuSelect }]}
              />
              <SearchExpand
                items={[{ id: "s1", title: "PBF", category: "Policy", subtitle: "Predict", to: "/policies" }]}
                onNavigate={onNav}
              />
              <LiquidHeartButton itemId="test-item" label="Test" />
            </div>
          }
        />
      </Routes>
    </MemoryRouter>,
  );

  // HoldToConfirm keyboard confirm flow
  const holdBtn = screen.getByRole("button", { name: /Clear queue/i });
  fireEvent.keyDown(holdBtn, { key: "Enter" });
  const confirmBtn = screen.getByRole("button", { name: "Confirm" });
  fireEvent.click(confirmBtn);
  expect(onConfirm).toHaveBeenCalledTimes(1);

  // ProgressActionButton busy state
  expect(screen.getByRole("button", { name: /Running simulation/i })).toHaveAttribute("aria-busy", "true");

  // OriginMenu open + item select
  fireEvent.click(screen.getByRole("button", { name: /Templates/i }));
  fireEvent.click(screen.getByRole("menuitem", { name: /Preset One/i }));
  expect(onMenuSelect).toHaveBeenCalledTimes(1);

  // SearchExpand expand + navigate
  fireEvent.click(screen.getByRole("button", { name: /Search Project 23/i }));
  const input = screen.getByRole("searchbox");
  fireEvent.change(input, { target: { value: "PBF" } });
  fireEvent.click(screen.getByRole("option", { name: /PBF/i }));
  expect(onNav).toHaveBeenCalledTimes(1);

  // LiquidHeart toggle
  const heart = screen.getByRole("button", { name: /Bookmark item/i });
  expect(heart).toHaveAttribute("aria-pressed", "false");
  await act(async () => {
    fireEvent.click(heart);
  });
  expect(heart).toHaveAttribute("aria-pressed", "true");
});
