from flask import Flask, render_template, request, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime
import joblib

app = Flask(__name__)

# Database Configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///patients.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Initialize database
db = SQLAlchemy(app)

# Load ML model
model = joblib.load('health_model.pkl')


# Database Model
class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(100), nullable=False)
    dob = db.Column(db.String(20), nullable=False)
    email = db.Column(db.String(100), nullable=False)
    glucose = db.Column(db.Float, nullable=False)
    haemoglobin = db.Column(db.Float, nullable=False)
    cholesterol = db.Column(db.Float, nullable=False)
    remarks = db.Column(db.String(200), nullable=False)


# Create tables
with app.app_context():
    db.create_all()


# Prediction Function
def predict_health(glucose, haemoglobin, cholesterol):

    prediction = model.predict(
        [[glucose, haemoglobin, cholesterol]]
    )[0]

    if prediction == 0:
        return "Healthy"

    elif prediction == 1:
        return "Diabetes Risk"

    elif prediction == 2:
        return "Anemia Risk"

    else:
        return "Heart Disease Risk"


# Home Page
@app.route('/')
def index():

    patients = Patient.query.all()

    return render_template(
        'index.html',
        patients=patients
    )


# Add Patient
@app.route('/add', methods=['GET', 'POST'])
def add_patient():

    if request.method == 'POST':

        full_name = request.form['full_name']
        dob = request.form['dob']
        email = request.form['email']

        glucose = float(request.form['glucose'])
        haemoglobin = float(request.form['haemoglobin'])
        cholesterol = float(request.form['cholesterol'])

        # Validate DOB
        dob_date = datetime.strptime(
            dob,
            '%Y-%m-%d'
        ).date()

        if dob_date > datetime.today().date():
            return "Date of birth cannot be in the future"

        # Predict health condition
        remarks = predict_health(
            glucose,
            haemoglobin,
            cholesterol
        )

        # Create patient object
        patient = Patient(
            full_name=full_name,
            dob=dob,
            email=email,
            glucose=glucose,
            haemoglobin=haemoglobin,
            cholesterol=cholesterol,
            remarks=remarks
        )

        db.session.add(patient)
        db.session.commit()

        return redirect(url_for('index'))

    return render_template('add_patient.html')


# Edit Patient
@app.route('/edit/<int:id>', methods=['GET', 'POST'])
def edit_patient(id):

    patient = Patient.query.get_or_404(id)

    if request.method == 'POST':

        patient.full_name = request.form['full_name']
        patient.dob = request.form['dob']
        patient.email = request.form['email']

        patient.glucose = float(request.form['glucose'])
        patient.haemoglobin = float(request.form['haemoglobin'])
        patient.cholesterol = float(request.form['cholesterol'])

        # Update prediction
        patient.remarks = predict_health(
            patient.glucose,
            patient.haemoglobin,
            patient.cholesterol
        )

        db.session.commit()

        return redirect(url_for('index'))

    return render_template(
        'edit_patient.html',
        patient=patient
    )


# Delete Patient
@app.route('/delete/<int:id>')
def delete_patient(id):

    patient = Patient.query.get_or_404(id)

    db.session.delete(patient)
    db.session.commit()

    return redirect(url_for('index'))


# Run Application
if __name__ == '__main__':
    app.run(debug=True)