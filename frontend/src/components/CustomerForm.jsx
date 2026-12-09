
import { useState } from "react";

function CustomerForm({ onSubmit, loading }) {
  const [formData, setFormData] = useState({
    tenure_months: "",
    contract: "",
    internet_service: "",
    monthly_charges: "",
    total_charges: "",
    num_support_calls: "",
    late_payments: "",
    payment_method: "",
  });

  const handleChange = (event) => {
    const { name, value } = event.target;

    setFormData((previous) => ({
      ...previous,
      [name]: value,
    }));
  };

  const handleSubmit = (event) => {
    event.preventDefault();

    const numericFields = [
      "tenure_months",
      "monthly_charges",
      "total_charges",
      "num_support_calls",
      "late_payments",
    ];

    const customerData = { ...formData };

    numericFields.forEach((field) => {
      customerData[field] =
        formData[field] === "" ? null : Number(formData[field]);
    });

    Object.keys(customerData).forEach((field) => {
      if (customerData[field] === "") {
        customerData[field] = null;
      }
    });

    onSubmit(customerData);
  };

  return (
    <form onSubmit={handleSubmit}>
      <div className="form-grid">
        <div className="form-group">
          <label>Tenure (Months)</label>
          <input
            type="number"
            name="tenure_months"
            min="0"
            value={formData.tenure_months}
            onChange={handleChange}
            placeholder="Example: 24"
          />
        </div>

        <div className="form-group">
          <label>Contract</label>
          <select
            name="contract"
            value={formData.contract}
            onChange={handleChange}
          >
            <option value="">Select contract</option>
            <option value="Month-to-month">Month-to-month</option>
            <option value="One year">One year</option>
            <option value="Two year">Two year</option>
          </select>
        </div>

        <div className="form-group">
          <label>Internet Service</label>
          <select
            name="internet_service"
            value={formData.internet_service}
            onChange={handleChange}
          >
            <option value="">Select service</option>
            <option value="DSL">DSL</option>
            <option value="Fiber optic">Fiber optic</option>
            <option value="No">No Internet</option>
          </select>
        </div>

        <div className="form-group">
          <label>Monthly Charges</label>
          <input
            type="number"
            name="monthly_charges"
            min="0"
            step="0.01"
            value={formData.monthly_charges}
            onChange={handleChange}
            placeholder="Example: 75.50"
          />
        </div>

        <div className="form-group">
          <label>Total Charges</label>
          <input
            type="number"
            name="total_charges"
            min="0"
            step="0.01"
            value={formData.total_charges}
            onChange={handleChange}
            placeholder="Example: 1800"
          />
        </div>

        <div className="form-group">
          <label>Support Calls</label>
          <input
            type="number"
            name="num_support_calls"
            min="0"
            value={formData.num_support_calls}
            onChange={handleChange}
            placeholder="Example: 3"
          />
        </div>

        <div className="form-group">
          <label>Late Payments</label>
          <input
            type="number"
            name="late_payments"
            min="0"
            value={formData.late_payments}
            onChange={handleChange}
            placeholder="Example: 1"
          />
        </div>

        <div className="form-group">
          <label>Payment Method</label>
          <select
            name="payment_method"
            value={formData.payment_method}
            onChange={handleChange}
          >
            <option value="">Select payment method</option>
            <option value="Electronic check">Electronic check</option>
            <option value="Mailed check">Mailed check</option>
            <option value="Bank transfer (automatic)">
              Bank transfer (automatic)
            </option>
            <option value="Credit card (automatic)">
              Credit card (automatic)
            </option>
          </select>
        </div>
      </div>

      <button type="submit" disabled={loading}>
        {loading ? "Predicting..." : "Predict Churn"}
      </button>
    </form>
  );
}

export default CustomerForm;
