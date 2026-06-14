from flask import Flask, render_template, request, redirect, url_for, session
import pickle

app = Flask(__name__)
app.secret_key = 'spam_detector_secret_key_123' # needed for sessions

# Login credentials - change these
USERNAME = 'admin'
PASSWORD = 'admin123'

# Load models once
cv = pickle.load(open('cv.pkl', 'rb'))
nb = pickle.load(open('nb.pkl', 'rb'))
lr = pickle.load(open('lr.pkl', 'rb'))
svm = pickle.load(open('svm.pkl', 'rb'))

@app.route('/')
def login():
    if 'user' in session:
        return redirect(url_for('home'))
    return render_template('login.html')

@app.route('/login', methods=['POST'])
def do_login():
    username = request.form['username']
    password = request.form['password']

    if username == USERNAME and password == PASSWORD:
        session['user'] = username
        return redirect(url_for('home'))
    else:
        return render_template('login.html', error='Invalid username or password')

@app.route('/home')
def home():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'user' not in session:
        return redirect(url_for('login'))

    msg = request.form['message']
    algos = request.form.getlist('algos')
    msg_cv = cv.transform([msg])

    results = []
    models = {'nb': nb, 'lr': lr, 'svm': svm}

    for algo in algos:
        model = models[algo]
        pred = model.predict(msg_cv)[0]
        proba = model.predict_proba(msg_cv)[0][1]
        

        results.append({
            'name': algo.upper(),
            'pred': 'SPAM' if pred == 1 else 'Not Spam',
            'class': 'spam' if pred == 1 else 'ham',
            'acc': f"{proba*100:.2f}%"
        })

    return render_template('index.html', msg=msg, results=results)

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('login'))

if __name__ == '__main__':
    app.run(debug=True)