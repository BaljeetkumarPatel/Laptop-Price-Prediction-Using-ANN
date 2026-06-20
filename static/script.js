const form = document.querySelector("#predict-form");
const resetButton = document.querySelector("#reset-btn");
const priceOutput = document.querySelector("#price-output");
const resultNote = document.querySelector("#result-note");
const summary = document.querySelector("#spec-summary");
const visualBrand = document.querySelector("#visual-brand");
const submitButton = form.querySelector("button[type='submit']");

const summaryFields = [
    ["Company", "Company"],
    ["TypeName", "Type"],
    ["Inches", "Size"],
    ["Ram", "RAM"],
    ["Memory", "Storage"],
    ["OpSys", "OS"],
    ["Weight", "Weight"],
];

function getFormData() {
    return Object.fromEntries(new FormData(form).entries());
}

function updateSummary() {
    const data = getFormData();
    visualBrand.textContent = data.Company || "Laptop";

    summary.innerHTML = summaryFields.map(([key, label]) => {
        let value = data[key] || "-";
        if (key === "Inches") {
            value = `${value}"`;
        }
        if (key === "Ram") {
            value = `${value} GB`;
        }
        if (key === "Weight") {
            value = `${value} kg`;
        }

        return `
            <div class="summary-item">
                <span>${label}</span>
                <span>${value}</span>
            </div>
        `;
    }).join("");
}

function resetForm() {
    for (const [key, value] of Object.entries(window.DEFAULT_VALUES)) {
        const field = form.elements[key];
        if (field) {
            field.value = value;
        }
    }

    priceOutput.textContent = "Ready";
    priceOutput.classList.remove("is-error");
    resultNote.textContent = "Submit the specs to run your saved ANN model.";
    updateSummary();
}

async function predict(event) {
    event.preventDefault();

    const payload = getFormData();
    payload.Inches = Number(payload.Inches);
    payload.Ram = Number(payload.Ram);
    payload.Weight = Number(payload.Weight);

    submitButton.disabled = true;
    priceOutput.textContent = "Predicting";
    priceOutput.classList.remove("is-error");
    resultNote.textContent = "Sending these specs through the trained ANN...";

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify(payload),
        });
        const result = await response.json();

        if (!response.ok || !result.ok) {
            throw new Error(result.error || "Prediction failed.");
        }

        priceOutput.textContent = result.formatted;
        resultNote.textContent = "Prediction generated from ann_model.pkl using the notebook preprocessing.";
    } catch (error) {
        priceOutput.textContent = "Check inputs";
        priceOutput.classList.add("is-error");
        resultNote.textContent = error.message;
    } finally {
        submitButton.disabled = false;
    }
}

form.addEventListener("input", updateSummary);
form.addEventListener("change", updateSummary);
form.addEventListener("submit", predict);
resetButton.addEventListener("click", resetForm);

updateSummary();
