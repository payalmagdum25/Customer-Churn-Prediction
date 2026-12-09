
const API_BASE_URL = "http://127.0.0.1:8000";

export async function predictChurn(customerData) {
  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify(customerData),
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(
      data.detail || "Unable to generate churn prediction."
    );
  }

  return data;
}

export async function getPredictionHistory(limit = 10) {
  const response = await fetch(
    `${API_BASE_URL}/predictions?limit=${limit}`
  );

  const data = await response.json();

  if (!response.ok) {
    throw new Error("Unable to fetch prediction history.");
  }

  return data;
}
