# 🔬 Diabetes Prediction Web Application

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-blue?style=for-the-badge&logo=python" alt="Python">
  <img src="https://img.shields.io/badge/Flask-3.0.0-green?style=for-the-badge&logo=flask" alt="Flask">
  <img src="https://img.shields.io/badge/XGBoost-2.0.3-orange?style=for-the-badge&logo=xgboost" alt="XGBoost">
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge" alt="License">
</p>

A professional web-based machine learning application that predicts diabetes risk based on patient medical data. Built with Flask and multiple ML algorithms, featuring an intuitive Bootstrap-based UI for healthcare professionals.

---

## 📋 Table of Contents

- [Features](#-features)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Model Training](#-model-training)
- [Deployment](#-deployment)
- [API Endpoints](#-api-endpoints)
- [Screenshots](#-screenshots)
- [Contributing](#-contributing)
- [License](#-license)

---

## ✨ Features

- **🔮 Diabetes Prediction**: Upload CSV files with patient medical data for instant diabetes risk assessment
- **📊 Batch Processing**: Process multiple patient records simultaneously
- **📥 Download Results**: Export prediction results as CSV files
- **📚 Past Records**: View and download previous prediction records
- **📈 Model Visualization**: Feature importance and confusion matrix visualizations
- **🎨 Responsive UI**: Clean, professional Bootstrap-based interface
- **🧠 Multiple ML Models**: Logistic Regression, Random Forest, and XGBoost with automatic best model selection

---

## 🛠 Tech Stack

| Category                | Technology                   |
| ----------------------- | ---------------------------- |
| **Frontend**            | HTML5, CSS3, Bootstrap 5.3   |
| **Backend**             | Python 3.11+, Flask 3.0      |
| **Machine Learning**    | Scikit-learn, XGBoost, NumPy |
| **Data Processing**     | Pandas                       |
| **Visualization**       | Matplotlib, Seaborn          |
| **Model Serialization** | Joblib                       |

---

## 📁 Project Structure

```
DiabetesPrediction/
├── data/                          # Data files
│   ├── diabetes.csv              # Training dataset
│   └── prediction_template.csv   # CSV template for predictions
├── models/                       # Trained ML models
│   ├── best_model.pkl            # Best performing model
│   └── scaler.pkl                # Feature scaler
├── reports/                      # Visualization reports
│   ├── confusion_matrix.png      # Model confusion matrix
│   └── feature_importance.png    # Feature importance chart
├── results/                      # Prediction results storage
├── src/                          # Source code
│   ├── app.py                    # Flask web application
│   ├── train.py                  # Model training script
│   └── templates/                # HTML templates
│       ├── layout.html           # Base layout template
│       ├── index.html            # Home/prediction page
│       ├── records.html          # Past records page
│       ├── dataset.html          # Dataset download page
│       └── about.html            # About diabetes page
├── .env                          # Environment variables
├── .gitignore                    # Git ignore patterns
├── requirements.txt              # Python dependencies
└── README.md                     # Project documentation
```

---

## 🚀 Installation

### Prerequisites

- Python 3.11 or higher
- Git

### Clone the Repository

```bash
git clone https://github.com/yourusername/DiabetesPrediction.git
cd DiabetesPrediction
```

### Create Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/MacOS
python3 -m venv venv
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## 🎯 Usage

### Running the Web Application

```bash
cd src
python app.py
```

The application will start at `http://localhost:5001`

### Making Predictions

1. Navigate to the home page
2. Download the prediction template from the Dataset page
3. Fill in patient data following the template format
4. Upload the CSV file
5. Click "Predict" to get results
6. Download the results CSV

### Input Data Format

The CSV file must contain the following columns:

| Column                   | Description                                    | Example |
| ------------------------ | ---------------------------------------------- | ------- |
| Pregnancies              | Number of pregnancies                          | 2       |
| Glucose                  | Plasma glucose concentration                   | 120     |
| BloodPressure            | Diastolic blood pressure (mm Hg)               | 70      |
| SkinThickness            | Triceps skin fold thickness (mm)               | 20      |
| Insulin                  | 2-Hour serum insulin (mu U/ml)                 | 85      |
| BMI                      | Body mass index (weight in kg/(height in m)^2) | 25.5    |
| DiabetesPedigreeFunction | Diabetes pedigree function                     | 0.35    |
| Age                      | Age in years                                   | 33      |

---

## 🧠 Model Training

To retrain the model with new data:

```bash
cd src
python train.py
```

### Training Process

1. **Data Loading**: Loads the diabetes dataset from `data/diabetes.csv`
2. **Preprocessing**: Replaces zero values with median for medical columns
3. **Feature Scaling**: Standardizes features using StandardScaler
4. **Model Training**: Trains three models with GridSearchCV:
   - Logistic Regression
   - Random Forest
   - XGBoost
5. **Model Selection**: Automatically selects the best performing model
6. **Evaluation**: Generates confusion matrix and feature importance visualizations

### Saved Artifacts

- `models/best_model.pkl` - Best trained model
- `models/scaler.pkl` - Feature scaler for preprocessing
- `reports/confusion_matrix.png` - Confusion matrix visualization
- `reports/feature_importance.png` - Feature importance chart
- `data/prediction_template.csv` - CSV template for predictions

---

## 🌐 Deployment

### Local Production Run

```bash
# Set environment variables
export FLASK_ENV=production
export DEBUG=False

# Run the app
cd src
python app.py
```

### Deployment to Cloud Platforms

#### Railway

```bash
# Install Railway CLI
railway login

# Initialize Railway project
railway init

# Set environment variables in Railway dashboard
# FLASK_APP=src/app.py
# PYTHON_VERSION=3.11

# Deploy
railway up
```

#### Render

1. Connect your GitHub repository to Render
2. Set the following:
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `cd src && python app.py`
   - Python Version: `3.11`

#### Heroku

```bash
# Create Procfile
echo "web: cd src && python app.py" > Procfile

# Initialize git (if not already)
git init
git add .
git commit -m "Initial commit"

# Create Heroku app
heroku create your-app-name

# Set environment variables
heroku config:set FLASK_APP=src/app.py

# Deploy
git push heroku main
```

---

## 🔌 API Endpoints

| Endpoint               | Method | Description                             |
| ---------------------- | ------ | --------------------------------------- |
| `/`                    | GET    | Home page with prediction form          |
| `/predict`             | POST   | Process CSV file and return predictions |
| `/records`             | GET    | View past prediction records            |
| `/download/<filename>` | GET    | Download result CSV file                |
| `/dataset`             | GET    | Download training dataset               |
| `/about`               | GET    | Information about diabetes              |

---

## 📸 Screenshots

### Home Page

- Clean prediction form with file upload
- Real-time prediction results
- Downloadable CSV export

### Past Records

- Chronological list of predictions
- One-click download functionality

---

## 🤝 Contributing

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing-feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- [Pima Indians Diabetes Dataset](https://www.kaggle.com/uciml/pima-indians-diabetes-database) - Original dataset
- [Scikit-learn](https://scikit-learn.org/) - Machine learning library
- [XGBoost](https://xgboost.readthedocs.io/) - Gradient boosting library
- [Flask](https://flask.palletsprojects.com/) - Web framework

---

## 📊 Model Performance

The best model (XGBoost) achieves approximately **77% accuracy** on the test set with proper hyperparameter tuning through GridSearchCV.

### Features Importance

The top predictive features are:

1. Glucose Level
2. BMI
3. Age
4. Diabetes Pedigree Function
5. Blood Pressure

---

<p align="center">Made with ❤️ for healthcare professionals</p>
