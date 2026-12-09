
import { useState } from "react";
import CustomerForm from "./components/CustomerForm";
import PredictionHistory from "./components/PredictionHistory";
import { predictChurn } from "./services/api";
import "./App.css";

function App() {
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);

  const handlePrediction = async (customerData) => {
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const prediction = await predictChurn(customerData);
      setResult(prediction);

      // Refresh prediction history after successful prediction
      setRefreshKey((previous) => previous + 1);
    } catch (err) {
      setError(err.message || "Something went wrong.");
    } finally {
      setLoading(false);
    }
  };

  const probability = result
    ? (result.churn_probability * 100).toFixed(2)
    : null;

  const riskLevel =
    probability === null
      ? ""
      : probability >= 70
        ? "High Risk"
        : probability >= 40
          ? "Medium Risk"
          : "Low Risk";

  return (
    <div className="app-container">
      <header className="app-header">
        <h1>Customer Churn Prediction</h1>
        <p>AI-powered customer retention risk analysis</p>
      </header>

      <main className="main-content">
        <section className="form-card">
          <h2>Customer Information</h2>
          <p>Enter customer details to predict churn probability.</p>

          <CustomerForm
            onSubmit={handlePrediction}
            loading={loading}
          />

          {error && (
            <div className="error-message">
              {error}
            </div>
          )}
        </section>

        {result && (
          <section className="result-card">
            <h2>Prediction Result</h2>

            <div className="result-details">
              <div>
                <span>Churn Probability</span>
                <h3>{probability}%</h3>
              </div>

              <div>
                <span>Prediction</span>
                <h3>{result.churn_prediction}</h3>
              </div>

              <div>
                <span>Risk Level</span>
                <h3>{riskLevel}</h3>
              </div>
            </div>

            <p className="model-version">
              Model Version: {result.model_version}
            </p>
          </section>
        )}

        <PredictionHistory refreshKey={refreshKey} />
      </main>
    </div>
  );
}

export default App;
