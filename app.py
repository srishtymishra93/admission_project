from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__, template_folder='templates')
app.config['TEMPLATES_AUTO_RELOAD'] = True

# Debug: check kaunsa file load ho raha
print("TEMPLATE PATH:", os.path.abspath("templates/index.html"))

# Load model
model = pickle.load(open('model/model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get values from form
        gre = float(request.form['gre'])
        toefl = float(request.form['toefl'])
        cgpa = float(request.form['cgpa'])
        rating = float(request.form['rating'])
        sop = float(request.form['sop'])
        lor = float(request.form['lor'])
        research = float(request.form['research'])

        # Arrange input (7 features)
        data = np.array([[gre, toefl, rating, sop, lor, cgpa, research]])

        # Prediction in %
        prediction = round(model.predict(data)[0] * 100, 2)

        return render_template('result.html', result=prediction)

    except Exception as e:
        return f"Error: {str(e)}"


if __name__ == "__main__":
    app.run(debug=True, use_reloader=True)