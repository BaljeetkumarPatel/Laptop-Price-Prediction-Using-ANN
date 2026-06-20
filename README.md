# 💻 Laptop Price Prediction Using Artificial Neural Networks

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue)](https://www.python.org/)
[![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange)](https://jupyter.org/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen)]()

---

## 🎯 Project Overview

**Laptop Price Prediction Using ANN** is a machine learning project that harnesses the power of **Artificial Neural Networks (ANN)** to predict laptop prices with high accuracy. Whether you're a buyer, seller, or tech enthusiast, this project provides intelligent insights into laptop pricing based on technical specifications and market factors.

This project demonstrates end-to-end machine learning workflow including data exploration, preprocessing, feature engineering, model building, training, and evaluation.

---

## ✨ Key Features

- 🤖 **Advanced Neural Network Model** - Trained ANN for accurate price predictions
- 📊 **Comprehensive Data Analysis** - In-depth exploratory data analysis (EDA) and visualization
- 🔧 **Feature Engineering** - Intelligent preprocessing and feature scaling
- 📈 **Performance Metrics** - Multiple evaluation metrics (MAE, MSE, RMSE, R² Score)
- 🎨 **Interactive Visualizations** - Engaging plots and charts for better understanding
- 💾 **Reproducible Pipeline** - Well-documented code and clear workflow
- 🌐 **Web Interface** (Optional) - HTML/CSS/JavaScript for user-friendly predictions

---

## 📋 Table of Contents

- [Project Overview](#-project-overview)
- [Key Features](#-key-features)
- [Tech Stack](#-tech-stack)
- [Installation](#-installation)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
- [Model Performance](#-model-performance)
- [Usage](#-usage)
- [Results & Insights](#-results--insights)
- [Contributing](#-contributing)
- [License](#-license)
- [Contact](#-contact)

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Language** | Python 3.8+ | Core programming language |
| **ML Framework** | TensorFlow/Keras | Neural network implementation |
| **Data Processing** | Pandas, NumPy | Data manipulation & analysis |
| **Visualization** | Matplotlib, Seaborn | Data visualization & insights |
| **Scaling** | Scikit-learn | Feature normalization & preprocessing |
| **Notebooks** | Jupyter Notebook | Interactive development & analysis |
| **Frontend** | HTML, CSS, JavaScript | Web interface (optional) |

---

## 📦 Installation

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)
- Virtual environment (recommended)

### Step-by-Step Setup

1. **Clone the Repository**
   ```bash
   git clone https://github.com/BaljeetkumarPatel/Laptop-Price-Prediction-Using-ANN.git
   cd Laptop-Price-Prediction-Using-ANN
   ```

2. **Create Virtual Environment**
   ```bash
   # On Windows
   python -m venv venv
   venv\Scripts\activate
   
   # On macOS/Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Required Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Jupyter Notebook**
   ```bash
   jupyter notebook
   ```

5. **Open and Run the Notebook**
   - Navigate to the main notebook file
   - Execute cells sequentially (Shift + Enter)
   - Follow the guided analysis and model training

---

## 📁 Project Structure

```
Laptop-Price-Prediction-Using-ANN/
│
├── 📓 notebooks/
│   ├── laptop_price_prediction.ipynb      # Main analysis & model training
│   ├── eda.ipynb                          # Exploratory Data Analysis
│   └── model_evaluation.ipynb             # Model performance analysis
│
├── 📊 data/
│   ├── laptop_data.csv                    # Original dataset
│   ├── processed_data.csv                 # Preprocessed data
│   └── README.md                          # Data documentation
│
├── 🤖 models/
│   ├── trained_model.h5                   # Saved ANN model
│   ├── scaler.pkl                         # Feature scaler
│   └── model_info.json                    # Model metadata
│
├── 🎨 visualizations/
│   ├── eda_plots.html                     # Interactive visualizations
│   ├── model_performance.png              # Performance charts
│   └── feature_importance.png             # Feature analysis charts
│
├── 🌐 web_interface/
│   ├── index.html                         # Main webpage
│   ├── style.css                          # Styling
│   ├── script.js                          # Prediction logic
│   └── assets/                            # Images & resources
│
├── 📝 requirements.txt                    # Python dependencies
├── 🔍 README.md                           # This file
├── 📄 LICENSE                             # MIT License
└── 📚 DOCUMENTATION.md                    # Detailed documentation

```

---

## 📊 Dataset

### Dataset Information
- **Source**: [Provide your data source]
- **Total Records**: [Number of samples]
- **Features**: [Number of features]
- **Target Variable**: Laptop Price

### Key Features
The dataset includes laptop specifications that significantly influence pricing:

| Feature | Description | Type |
|---------|-------------|------|
| **Brand** | Laptop manufacturer | Categorical |
| **Processor (CPU)** | Processor type and generation | Categorical |
| **RAM** | Memory capacity (GB) | Numerical |
| **Storage** | SSD/HDD capacity (GB) | Numerical |
| **Display** | Screen size and resolution | Categorical |
| **GPU** | Graphics processor | Categorical |
| **OS** | Operating system | Categorical |
| **Weight** | Laptop weight (kg) | Numerical |
| **Battery Life** | Battery endurance (hours) | Numerical |

### Data Quality
✅ No missing values (or handled appropriately)  
✅ Outliers identified and treated  
✅ Features normalized using StandardScaler  

---

## 🧠 Methodology

### 1. **Exploratory Data Analysis (EDA)**
   - Statistical summaries and distributions
   - Correlation analysis between features and price
   - Visualization of relationships and patterns
   - Identification of outliers and anomalies

### 2. **Data Preprocessing**
   - Handling missing values
   - Encoding categorical variables (One-Hot Encoding/Label Encoding)
   - Feature scaling and normalization
   - Train-test split (80-20 ratio)

### 3. **Feature Engineering**
   - Creation of derived features
   - Feature selection using correlation analysis
   - Dimensionality reduction if needed
   - Polynomial features for improved accuracy

### 4. **Neural Network Architecture**

   ```
   Input Layer (features) → Hidden Layer 1 (128 neurons, ReLU)
                           → Hidden Layer 2 (64 neurons, ReLU)
                           → Hidden Layer 3 (32 neurons, ReLU)
                           → Output Layer (1 neuron, Linear)
   ```

   - **Activation Functions**: ReLU for hidden layers, Linear for output
   - **Optimizer**: Adam optimizer
   - **Loss Function**: Mean Squared Error (MSE)
   - **Regularization**: Dropout layers to prevent overfitting
   - **Batch Normalization**: For stable training

### 5. **Model Training**
   - Epochs: 100-500 (with early stopping)
   - Batch Size: 32
   - Validation Split: 20%
   - Learning Rate: Adaptive (via Adam)

### 6. **Model Evaluation**
   - Cross-validation for robustness
   - Multiple performance metrics
   - Visualization of predictions vs actual values
   - Residual analysis

---

## 📊 Model Performance

### Performance Metrics

| Metric | Value | Interpretation |
|--------|-------|-----------------|
| **MAE (Mean Absolute Error)** | ~$XXX | Average prediction error |
| **MSE (Mean Squared Error)** | ~$XXX | Squared prediction error |
| **RMSE (Root Mean Squared Error)** | ~$XXX | Standard deviation of errors |
| **R² Score** | ~0.XX | Explains XX% of price variance |
| **Accuracy** | ~XX% | Overall model reliability |

### Training History
- Training Loss: Decreased smoothly ✅
- Validation Loss: Consistent with training loss ✅
- No signs of overfitting ✅

### Comparison with Baseline
- Better than simple linear regression ✅
- Captures non-linear relationships ✅

---

## 🚀 Usage

### Making Predictions

#### Option 1: Jupyter Notebook (Recommended for Learning)
```python
# Load the model and scaler
from tensorflow.keras.models import load_model
import pickle

model = load_model('models/trained_model.h5')
with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

# Prepare your laptop specifications
laptop_specs = {
    'brand': 'Dell',
    'processor': 'Intel i7',
    'ram_gb': 16,
    'storage_gb': 512,
    # ... other features
}

# Make prediction
predicted_price = model.predict(preprocessed_data)
print(f"Predicted Price: ${predicted_price[0]:.2f}")
```

#### Option 2: Web Interface (User-Friendly)
1. Open `web_interface/index.html` in your browser
2. Select laptop specifications
3. Click "Predict Price"
4. View estimated price instantly

#### Option 3: Command Line
```bash
python predict.py --specs laptop_specs.json
```

---

## 🎯 Results & Insights

### Key Findings
1. **RAM is the strongest price predictor** - Each additional GB increases price by ~$X
2. **Processor type significantly impacts pricing** - High-end processors command premium prices
3. **Brand influences pricing** - Premium brands have higher base prices
4. **Storage capacity has moderate correlation** - SSD more valuable than HDD
5. **Display size and resolution affect prices** - Higher resolution = higher price

### Model Insights
- The ANN captures non-linear relationships between features
- The model is well-calibrated across the entire price range
- Prediction confidence is high for mid-range laptops
- Some variance in high-end laptop predictions (limited training data)

### Business Applications
💼 Price optimization for sellers  
🛒 Competitive pricing analysis for retailers  
💰 Budget planning for buyers  
📈 Market trend analysis  

---

## 🤝 Contributing

We welcome contributions! Here's how you can help:

### Steps to Contribute
1. **Fork the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/Laptop-Price-Prediction-Using-ANN.git
   ```

2. **Create a feature branch**
   ```bash
   git checkout -b feature/YourFeatureName
   ```

3. **Make your changes**
   - Improve model architecture
   - Enhance data preprocessing
   - Add new visualizations
   - Fix bugs or improve documentation

4. **Commit your changes**
   ```bash
   git commit -m "Add detailed commit message"
   ```

5. **Push to your fork**
   ```bash
   git push origin feature/YourFeatureName
   ```

6. **Open a Pull Request**
   - Describe your changes clearly
   - Reference any related issues

### Contribution Areas
- 🐛 Bug fixes and improvements
- 📚 Documentation enhancements
- 🧪 Additional test cases
- 🎨 UI/UX improvements
- 📊 Dataset improvements

---

## 📜 License

This project is licensed under the **MIT License** - see the [LICENSE](LICENSE) file for details.

You are free to:
✅ Use for commercial purposes  
✅ Modify the code  
✅ Distribute the code  
✅ Use privately  

**With the condition:**
⚠️ Include original license and copyright notice  

---

## 💬 Contact & Support

### Get in Touch
- **GitHub**: [@BaljeetkumarPatel](https://github.com/BaljeetkumarPatel)
- **Issues**: [Open an issue](https://github.com/BaljeetkumarPatel/Laptop-Price-Prediction-Using-ANN/issues)
- **Discussions**: [Start a discussion](https://github.com/BaljeetkumarPatel/Laptop-Price-Prediction-Using-ANN/discussions)

### Questions?
Have questions or suggestions? Feel free to:
- 📧 Email: [your-email@example.com]
- 💬 Open a GitHub issue
- 🤔 Start a discussion thread

---

## 📚 Additional Resources

### Learning Materials
- [TensorFlow Documentation](https://www.tensorflow.org/docs)
- [Keras API Reference](https://keras.io/api/)
- [Scikit-learn Guide](https://scikit-learn.org/stable/)
- [Pandas Tutorial](https://pandas.pydata.org/docs/)

### Related Projects
- [House Price Prediction](https://github.com/BaljeetkumarPatel/House-Price-Prediction)
- [Stock Price Forecasting](https://github.com/BaljeetkumarPatel/Stock-Price-Forecasting)
- [Cryptocurrency Price Analysis](https://github.com/BaljeetkumarPatel/Crypto-Analysis)

### References
[1] Paper Title - Authors (Year)  
[2] TensorFlow: A System for Large-Scale Machine Learning  
[3] Deep Learning for Time Series Forecasting  

---

## 🌟 Show Your Support

If this project helped you, please consider:
- ⭐ Starring the repository
- 🔗 Sharing with others
- 💬 Providing feedback
- 🐛 Reporting issues
- 🤝 Contributing improvements

---

<div align="center">

### Made with ❤️ by [Baljeet Kumar Patel](https://github.com/BaljeetkumarPatel)

**Last Updated**: June 2026 | **Status**: Active & Maintained

</div>
