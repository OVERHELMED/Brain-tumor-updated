const form = document.getElementById("uploadForm");
const resultsCard = document.getElementById("resultsCard");
const resultsContainer = document.getElementById("results");

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  resultsCard.hidden = true;
  resultsContainer.innerHTML = "<p>Sending request...</p>";

  const imageFile = document.getElementById("imageInput").files[0];
  if (!imageFile) {
    alert("Please upload an MRI image before submitting.");
    return;
  }

  const formData = new FormData();
  if (imageFile) formData.append("image", imageFile);

  try {
    const API_BASE = window.API_BASE_URL || "http://localhost:8000";
    const response = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      throw new Error(`Server responded with ${response.status}`);
    }

    const data = await response.json();
    resultsContainer.innerHTML = `
      <div>
        <h3>Prediction</h3>
        <p><strong>Class:</strong> ${data.prediction}</p>
        <p><strong>Confidence:</strong> ${(data.confidence ?? "N/A")}</p>
        <h4>Probabilities:</h4>
        <pre>${JSON.stringify(data.probabilities, null, 2)}</pre>
        <h4>Uncertainty:</h4>
        <pre>${JSON.stringify(data.uncertainty, null, 2)}</pre>
      </div>
    `;
  } catch (error) {
    console.error(error);
    resultsContainer.innerHTML = `<p class="error">Error: ${error.message}</p>`;
  } finally {
    resultsCard.hidden = false;
  }
});

