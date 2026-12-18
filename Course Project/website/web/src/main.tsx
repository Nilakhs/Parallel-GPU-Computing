import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import "@fontsource/source-sans-3/400.css";
import "@fontsource/source-sans-3/600.css";
import "@fontsource/source-code-pro/400.css";
import "@fontsource/source-code-pro/600.css";
import "./tokens.css";
import "./styles.css";
import "./cosmic.css";
import Industry from "./pages/Industry";
import Overview from "./pages/Overview";
import Policies from "./pages/Policies";
import ResultsPage from "./pages/Results";
import Simulator from "./pages/Simulator";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Overview />} />
        <Route path="/policies" element={<Policies />} />
        <Route path="/schedulers" element={<Policies />} />
        <Route path="/simulator" element={<Simulator />} />
        <Route path="/results" element={<ResultsPage />} />
        <Route path="/lab" element={<ResultsPage />} />
        <Route path="/industry" element={<Industry />} />
      </Routes>
    </BrowserRouter>
  </StrictMode>,
);
