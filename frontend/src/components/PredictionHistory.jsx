
import { useEffect, useState } from "react";
import { getPredictionHistory } from "../services/api";

function PredictionHistory({ refreshKey }) {
    const [predictions, setPredictions] = useState([]);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState("");

    useEffect(() => {
        const fetchHistory = async () => {
            try {
                setLoading(true);
                setError("");

                const data = await getPredictionHistory(10);

                setPredictions(Array.isArray(data) ? data : data.predictions || []);
            } catch (err) {
                setError(err.message);
            } finally {
                setLoading(false);
            }
        };

        fetchHistory();
    }, [refreshKey]);

    if (loading) return <p>Loading prediction history...</p>;
    if (error) return <p className="error-message">{error}</p>;

    return (
        <section className="history-card">
            <h2>Recent Predictions</h2>

            {predictions.length === 0 ? (
                <p>No predictions available yet.</p>
            ) : (
                <div className="table-container">
                    <table>
                        <thead>
                            <tr>
                                <th>Customer</th>
                                <th>Churn Probability</th>
                                <th>Prediction</th>
                                <th>Model Version</th>
                                <th>Date</th>
                            </tr>
                        </thead>

                        <tbody>
                            {predictions.map((item) => {
                                const customer =
                                    typeof item.customer_input === "string"
                                        ? JSON.parse(item.customer_input)
                                        : item.customer_input || {};

                                return (
                                    <tr key={item.id}>
                                        <td>{customer.customer_id || `#${item.id}`}</td>
                                        <td>
                                            {(item.churn_probability * 100).toFixed(2)}%
                                        </td>
                                        <td>{item.churn_prediction}</td>
                                        <td>{item.model_version}</td>
                                        <td>
                                            {item.created_at
                                                ? new Date(item.created_at).toLocaleString()
                                                : "-"}
                                        </td>
                                    </tr>
                                );
                            })}
                        </tbody>
                    </table>
                </div>
            )}
        </section>
    );
}

export default PredictionHistory;
