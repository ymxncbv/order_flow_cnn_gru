import { NavLink, Route, Routes } from 'react-router-dom'
import './App.css'
import JobsPage from './pages/JobsPage'
import JobDetailPage from './pages/JobDetailPage'
import StoragePage from './pages/StoragePage'
import ConfigsPage from './pages/ConfigsPage'
import IngestionPage from './pages/IngestionPage'
import CandlesPage from './pages/CandlesPage'
import FeaturesPage from './pages/FeaturesPage'
import LabelsPage from './pages/LabelsPage'
import ExperimentsPage from './pages/ExperimentsPage'
import TrainingPage from './pages/TrainingPage'
import FundingPage from './pages/FundingPage'
import BacktestPage from './pages/BacktestPage'
import FinalTestPage from './pages/FinalTestPage'
import LiveTradingPage from './pages/LiveTradingPage'
import InterpretabilityPage from './pages/InterpretabilityPage'

function App() {
  return (
    <div className="app-shell">
      <header className="app-header">
        <h1>rnn_of orchestrator</h1>
        <nav>
          <NavLink to="/ingestion">Ingestion</NavLink>
          <NavLink to="/candles">Candles</NavLink>
          <NavLink to="/features">Features</NavLink>
          <NavLink to="/labels">Labels</NavLink>
          <NavLink to="/experiments">Experiments</NavLink>
          <NavLink to="/training">Training</NavLink>
          <NavLink to="/funding">Funding</NavLink>
          <NavLink to="/backtest">Backtest</NavLink>
          <NavLink to="/final-test">Final Test</NavLink>
          <NavLink to="/live-trading">Live Trading</NavLink>
          <NavLink to="/interpretability">Interpretability</NavLink>
          <NavLink to="/" end>
            Jobs
          </NavLink>
          <NavLink to="/configs">Configs</NavLink>
          <NavLink to="/storage">Storage</NavLink>
        </nav>
      </header>
      <main className="app-main">
        <Routes>
          <Route path="/" element={<JobsPage />} />
          <Route path="/jobs/:jobId" element={<JobDetailPage />} />
          <Route path="/ingestion" element={<IngestionPage />} />
          <Route path="/candles" element={<CandlesPage />} />
          <Route path="/features" element={<FeaturesPage />} />
          <Route path="/labels" element={<LabelsPage />} />
          <Route path="/experiments" element={<ExperimentsPage />} />
          <Route path="/training" element={<TrainingPage />} />
          <Route path="/funding" element={<FundingPage />} />
          <Route path="/backtest" element={<BacktestPage />} />
          <Route path="/final-test" element={<FinalTestPage />} />
          <Route path="/live-trading" element={<LiveTradingPage />} />
          <Route path="/interpretability" element={<InterpretabilityPage />} />
          <Route path="/configs" element={<ConfigsPage />} />
          <Route path="/storage" element={<StoragePage />} />
        </Routes>
      </main>
    </div>
  )
}

export default App
