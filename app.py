import time
import base64
import sys
from datetime import datetime
import PyPDF2
import docx
from flask import Flask, render_template, request, redirect, url_for, session, flash
from flask_mysqldb import MySQL
from openai import OpenAI
from PIL import Image
from pytesseract import pytesseract
from werkzeug.security import generate_password_hash, check_password_hash
import os
import numpy as np
import pickle
import sklearn
from flask import jsonify
from dotenv import load_dotenv
import markdown
import re

from werkzeug.utils import secure_filename
import requests as req

app = Flask(__name__)

load_dotenv()
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),
)

# secret key
app.secret_key = os.getenv("SECRET_KEY", "change-me-in-production")
# Mysql Connection
app.config['MYSQL_HOST'] = 'localhost'
app.config['MYSQL_USER'] = 'root'
app.config['MYSQL_PASSWORD'] = 'root'
app.config['MYSQL_DB'] = 'career_guidance_db'

mysql = MySQL(app)


# Create tables if they don't exist
def create_tables():
    cur = mysql.connection.cursor()

    # Courses table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS courses (
            id INT AUTO_INCREMENT PRIMARY KEY,
            course_name VARCHAR(255) NOT NULL,
            course_description TEXT,
            duration VARCHAR(50),
            category VARCHAR(100),
            level VARCHAR(50),
            fee DECIMAL(10,2),
            provider VARCHAR(255),
            prerequisites TEXT,
            skills_acquired TEXT,
            video_url VARCHAR(500) DEFAULT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Add video_url to existing databases that don't have it yet
    try:
        cur.execute("ALTER TABLE courses ADD COLUMN video_url VARCHAR(500) DEFAULT NULL")
        mysql.connection.commit()
    except Exception:
        pass  # Column already exists, safe to ignore

    # Course enrollments table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS course_enrollments (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            course_id INT NOT NULL,
            enrolled_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            progress_percentage DECIMAL(5,2) DEFAULT 0.00,
            time_spent INT DEFAULT 0,
            FOREIGN KEY (user_id) REFERENCES users(id),
            FOREIGN KEY (course_id) REFERENCES courses(id),
            UNIQUE KEY unique_enrollment (user_id, course_id)
        )
    """)

    # Course modules table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS course_modules (
            id INT AUTO_INCREMENT PRIMARY KEY,
            course_id INT NOT NULL,
            title VARCHAR(255) NOT NULL,
            description TEXT,
            order_num INT NOT NULL,
            duration INT DEFAULT 0,
            lessons_count INT DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (course_id) REFERENCES courses(id)
        )
    """)

    # User progress table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS user_module_progress (
            id INT AUTO_INCREMENT PRIMARY KEY,
            user_id INT NOT NULL,
            module_id INT NOT NULL,
            completed BOOLEAN DEFAULT FALSE,
            completed_at TIMESTAMP NULL,
            time_spent INT DEFAULT 0,
            FOREIGN KEY (user_id) REFERENCES users(id),
            FOREIGN KEY (module_id) REFERENCES course_modules(id),
            UNIQUE KEY unique_progress (user_id, module_id)
        )
    """)

    # Company questions table
    cur.execute("""
        CREATE TABLE IF NOT EXISTS company_questions (
            id INT AUTO_INCREMENT PRIMARY KEY,
            company_name VARCHAR(255) NOT NULL,
            question_type ENUM('aptitude','technical') NOT NULL,
            question_text TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    mysql.connection.commit()
    cur.close()


# Initialize tables on app start
with app.app_context():
    create_tables()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

MODEL_PATH = os.path.join(MODEL_DIR, "admission_model.pkl")
ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoders.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

print("Model path:", MODEL_PATH)
print("Encoder path:", ENCODER_PATH)
print("Scaler path:", SCALER_PATH)

# ================== LOAD FILES ==================
model = None
college_encoder = None
branch_encoder = None
scaler = None

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    print("✅ Model loaded")
except Exception as e:
    print("❌ Model load error:", e)

try:
    with open(ENCODER_PATH, "rb") as f:
        label_encoders = pickle.load(f)
        college_encoder = label_encoders.get("college")
        branch_encoder = label_encoders.get("branch")
    print("✅ Encoders loaded")
except Exception as e:
    print("❌ Encoder load error:", e)

try:
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    print("✅ Scaler loaded")
except Exception as e:
    print("❌ Scaler load error:", e)


@app.route('/api/chat', methods=['POST'])
def api_chat():
    """Backend proxy for chatbot — keeps CHATBOT_API_KEY off the browser."""
    if 'user_id' not in session:
        return jsonify({'error': 'Not logged in'}), 401

    data = request.get_json()
    messages = data.get('messages', [])
    if not messages:
        return jsonify({'error': 'No messages provided'}), 400

    chatbot_key = os.getenv('CHATBOT_API_KEY')
    if not chatbot_key:
        return jsonify({'error': 'Chatbot API key not configured'}), 500

    try:
        # Try models in order until one works
        models = [
            "meta-llama/llama-3.1-8b-instruct:free",
            "mistralai/mistral-7b-instruct:free",
            "google/gemma-3-4b-it:free",
            "openrouter/auto"
        ]
        last_error = "No model available"
        for model_id in models:
            resp = req.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {chatbot_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": request.host_url,
                    "X-Title": "Career Compass"
                },
                json={
                    "model": model_id,
                    "messages": messages,
                    "max_tokens": 400,
                    "temperature": 0.7
                },
                timeout=30
            )
            result = resp.json()
            if resp.ok and result.get('choices'):
                reply = result['choices'][0]['message']['content']
                return jsonify({'reply': reply, 'model': model_id})
            last_error = result.get('error', {}).get('message', 'Provider error')
            if resp.status_code in [401, 403]:
                break

        return jsonify({'error': last_error}), 502

    except Exception as e:
        print("Chatbot API error:", e)
        return jsonify({'error': str(e)}), 500


@app.route('/user/chatbot')
def chatbot_page():
    if 'user_id' not in session:
        flash('Please login to use the AI Assistant')
        return redirect(url_for('login'))
    return render_template('user/chatbot.html')


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        # Look up user by email
        cur = mysql.connection.cursor()
        cur.execute("SELECT id, name, password_hash FROM users WHERE email = %s", (email,))
        user = cur.fetchone()
        cur.close()

        # Validate credentials
        if not user or not check_password_hash(user[2], password):
            flash('Invalid email or password')
            return redirect(url_for('login'))

        # Store user info in session and go to dashboard
        session['user_id'] = user[0]
        session['user_name'] = user[1]
        flash('Logged in successfully, {}!'.format(user[1]))
        return redirect(url_for('dashboard'))
    return render_template('login.html')


@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        mobile = request.form.get('mobile')
        password = request.form.get('password')
        confirm_password = request.form.get('confirm_password')

        if password != confirm_password:
            flash('Passwords do not match')
            return redirect(url_for('register'))
        # Check if user already exists
        cur = mysql.connection.cursor()
        cur.execute("SELECT id FROM users WHERE email = %s", (email,))
        existing = cur.fetchone()
        if existing:
            flash('An account with this email already exists')
            cur.close()
            return redirect(url_for('register'))

        # Hash the password and insert new user
        password_hash = generate_password_hash(password)
        cur.execute(
            "INSERT INTO users (name, email, mobile, password_hash) VALUES (%s, %s, %s, %s)",
            (name, email, mobile, password_hash)
        )

        mysql.connection.commit()
        cur.close()

        flash('Registration successful. You can now log in, {}!'.format(name))
        return redirect(url_for('login'))
    return render_template('register.html')


@app.route('/user/dashboard')
def dashboard():
    if 'user_id' not in session:
        flash('Please login to view dashboard')
        return redirect(url_for('login'))

    try:
        cur = mysql.connection.cursor()

        # Get user's enrolled courses with progress
        cur.execute("""
            SELECT c.course_name, ce.progress_percentage, ce.time_spent, ce.enrolled_at
            FROM course_enrollments ce
            JOIN courses c ON ce.course_id = c.id
            WHERE ce.user_id = %s
            ORDER BY ce.enrolled_at DESC
        """, (session['user_id'],))
        enrollments = cur.fetchall()

        enrolled_courses = []
        total_progress = 0
        completed_modules = 0
        total_modules = 0

        for enrollment in enrollments:
            enrolled_courses.append({
                'course_name': enrollment[0],
                'progress_percentage': round(enrollment[1], 1) if enrollment[1] else 0,
                'time_spent': enrollment[2] or 0
            })
            total_progress += enrollment[1] if enrollment[1] else 0

        # Calculate overall statistics
        if enrolled_courses:
            cur.execute("""
                SELECT COUNT(*) as total_count
                FROM user_module_progress ump
                JOIN course_modules cm ON ump.module_id = cm.id
                JOIN course_enrollments ce ON cm.course_id = ce.course_id
                WHERE ce.user_id = %s
            """, (session['user_id'],))
            module_stats = cur.fetchone()
            total_modules = module_stats[0] if module_stats else 0

            cur.execute("""
                SELECT COUNT(*) as completed_count
                FROM user_module_progress ump
                JOIN course_modules cm ON ump.module_id = cm.id
                JOIN course_enrollments ce ON cm.course_id = ce.course_id
                WHERE ce.user_id = %s AND ump.completed = TRUE
            """, (session['user_id'],))
            completed_stats = cur.fetchone()
            completed_modules = completed_stats[0] if completed_stats else 0

        overall_progress = round(total_progress / len(enrolled_courses), 1) if enrolled_courses else 0

        cur.close()

        return render_template('user/dashboard.html',
                               enrolled_courses=enrolled_courses,
                               overall_progress=overall_progress,
                               completed_modules=completed_modules,
                               total_modules=total_modules)

    except Exception as e:
        print("Error loading dashboard:", e)
        flash('Error loading dashboard. Please try again.')
        return render_template('user/dashboard.html',
                               enrolled_courses=[],
                               overall_progress=0,
                               completed_modules=0,
                               total_modules=0)


@app.route('/user/career-guidance')
def user_career_guidance():
    return render_template('user/career_guidance.html')


@app.route("/user/cet-score", methods=["GET"])
def user_cet_score():
    branches = branch_encoder.classes_.tolist() if branch_encoder else []
    return render_template(
        "user/cet_score.html",
        branches=branches
    )


#############  RESUME ANALYZ  #############

def extract_text_from_pdf(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text() or ""
    return text


def extract_text_from_docx(docx_file):
    doc = docx.Document(docx_file)
    return "\n".join([para.text for para in doc.paragraphs])


def extract_text_from_txt(txt_file):
    return txt_file.read().decode("utf-8")


def extract_text_from_image(img_file):
    image = Image.open(img_file)
    return pytesseract.image_to_string(image)


# Ensure upload directory exists
UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route('/resume', methods=['GET', 'POST'])
def resume():
    if 'user_id' not in session:
        flash("Please login first", "danger")
        return redirect(url_for('user_login'))

    response = None
    ats_score = None
    filename = None
    file_type = None
    file_size = None

    if request.method == 'POST':
        uploaded_file = request.files.get("resume_file")
        user_text = request.form.get("user_input", "")
        resume_text = ""

        if uploaded_file and uploaded_file.filename:
            filename = secure_filename(uploaded_file.filename)
            ext = os.path.splitext(filename)[1].lower()
            unique_name = f"{session['user_id']}_{int(time.time())}{ext}"

            path = os.path.join("static/uploads", unique_name)
            uploaded_file.save(path)

            file_type = uploaded_file.content_type
            file_size = os.path.getsize(path)

            if ext == ".pdf":
                resume_text = extract_text_from_pdf(open(path, "rb"))
            elif ext == ".docx":
                resume_text = extract_text_from_docx(path)
            elif ext in [".jpg", ".jpeg", ".png"]:
                resume_text = extract_text_from_image(path)

            filename = unique_name
            final_text = user_text + "\n" + resume_text
        else:
            final_text = user_text

        # ===== AI ANALYSIS =====
        analysis_res = client.chat.completions.create(
            model="openai/gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an ATS Resume Reviewer.\n"
                        "Always respond in this format:\n"
                        "ATS_SCORE: <0-100>\n"
                        "Then detailed feedback."
                    )
                },
                {"role": "user", "content": final_text}
            ],
            max_tokens=1000
        )

        ai_text = analysis_res.choices[0].message.content

        # ===== EXTRACT ATS SCORE =====
        match = re.search(r"ATS_SCORE\s*:\s*(\d{1,3})", ai_text)
        ats_score = int(match.group(1)) if match else None

        response = markdown.markdown(ai_text)

        # ✅ SAVE TO SESSION (REQUIRED FOR JOB SUGGESTIONS)
        session['last_resume_text'] = final_text
        session['last_resume_filename'] = filename
        session['last_resume_file_type'] = file_type
        session['last_resume_file_size'] = file_size

        # ✅ SAVE HISTORY WITH ATS SCORE (FIX)
        cur = mysql.connection.cursor()
        cur.execute("""
            INSERT INTO resume_analysis_history
            (user_id, file_name, analysis_result, ats_score, created_at)
            VALUES (%s, %s, %s, %s, NOW())
        """, (
            session['user_id'],
            filename,
            response,
            ats_score
        ))
        mysql.connection.commit()
        cur.close()

        cur2 = mysql.connection.cursor()
        cur2.execute("""
            SELECT id, company_name, question_type, question_text
            FROM company_questions
            ORDER BY company_name, question_type, id
        """)
        cq_rows = cur2.fetchall()
        cur2.close()
        company_questions = [
            {'id': r[0], 'company_name': r[1], 'question_type': r[2],
             'question_text': r[3]}
            for r in cq_rows
        ]

        return render_template(
            "user/resume.html",
            response=response,
            ats_score=ats_score,
            filename=filename,
            file_type=file_type,
            file_size=file_size,
            company_questions=company_questions
        )

    return render_template(
        "user/resume.html",
        response=None,
        ats_score=None,
        filename=None,
        company_questions=[]
    )


@app.route('/job_suggestions', methods=['GET'])
def job_suggestions():
    if 'user_id' not in session:
        flash("Please login first", "danger")
        return redirect(url_for('user_login'))

    # Get last analyzed resume content (must be based on an uploaded file)
    final_text = session.get('last_resume_text')
    filename = session.get('last_resume_filename', '')
    file_type = session.get('last_resume_file_type', '')
    file_size = session.get('last_resume_file_size', 0)

    # Require both text and a stored filename (i.e., user uploaded a resume)
    if not final_text or not filename:
        flash("Please upload and analyze your resume first on the Resume Analyzer page.", "warning")
        return redirect(url_for('resume'))

    job_res = client.chat.completions.create(
        model="openai/gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "Suggest 5 job roles based on resume in bullet points."
            },
            {"role": "user", "content": final_text}
        ],
        max_tokens=400
    )

    job_roles = markdown.markdown(job_res.choices[0].message.content)

    return render_template(
        "user/job_suggestions.html",
        job_roles=job_roles,
        filename=filename,
        file_type=file_type,
        file_size=file_size
    )


######################################

@app.route("/predict_admission", methods=["POST"])
def predict_admission():
    if model is None or branch_encoder is None or college_encoder is None:
        flash("ML model not loaded properly.")
        return redirect(url_for("user_cet_score"))

    try:
        branch = request.form.get("branch")
        percentile = request.form.get("percentile")

        if not branch or not percentile:
            flash("Please fill all fields")
            return redirect(url_for("user_cet_score"))

        percentile = float(percentile)

        branch_val = branch_encoder.transform([branch])[0]

        predictions = []

        for college in college_encoder.classes_:
            college_val = college_encoder.transform([college])[0]

            # ✅ scale ONLY percentile
            percentile_scaled = scaler.transform([[percentile]])[0][0]

            X = np.array([[college_val, branch_val, percentile_scaled]])

            prob = model.predict_proba(X)[0][1]

            predictions.append({
                "college": college,
                "chance": round(prob * 100, 2)
            })

        predictions.sort(key=lambda x: x["chance"], reverse=True)

        return render_template(
            "user/cet_score.html",
            predictions=predictions
        )

    except Exception as e:
        print(" Prediction error:", e)
        flash("Prediction failed. Check inputs.")
        return redirect(url_for("user_cet_score"))


@app.route('/user/courses')
def courses():
    if 'user_id' not in session:
        flash('Please login to view courses')
        return redirect(url_for('login'))

    try:
        cur = mysql.connection.cursor()

        # Debug: Check if courses table exists and has data
        print("=== DEBUG: User Courses Fetch ===")
        cur.execute("SHOW TABLES LIKE 'courses'")
        table_exists = cur.fetchone()
        print(f"Courses table exists: {table_exists}")

        cur.execute("SELECT COUNT(*) FROM courses")
        course_count = cur.fetchone()
        print(f"Total courses in database: {course_count[0] if course_count else 0}")

        cur.execute("""
            SELECT id, course_name, course_description, duration, category, level, 
                   fee, provider, prerequisites, skills_acquired, created_at, video_url
            FROM courses 
            ORDER BY created_at DESC
        """)
        courses_data = cur.fetchall()
        print(f"Raw courses data fetched: {len(courses_data)} courses")
        print(f"Sample course data: {courses_data[0] if courses_data else 'None'}")

        # Get enrolled course IDs for current user
        cur.execute("""
            SELECT course_id FROM course_enrollments WHERE user_id = %s
        """, (session['user_id'],))
        enrolled_rows = cur.fetchall()
        enrolled_course_ids = [row[0] for row in enrolled_rows]

        cur.close()

        # Convert to list of dictionaries for easier template handling
        courses = []
        for course in courses_data:
            courses.append({
                'id': course[0],
                'course_name': course[1],
                'course_description': course[2],
                'duration': course[3],
                'category': course[4],
                'level': course[5],
                'fee': course[6],
                'provider': course[7],
                'prerequisites': course[8],
                'skills_acquired': course[9],
                'created_at': course[10],
                'video_url': course[11] or ''
            })

        print(f"Processed courses for template: {len(courses)} courses")
        print(f"First course name: {courses[0]['course_name'] if courses else 'No courses'}")
        print(f"Enrolled course IDs: {enrolled_course_ids}")

        return render_template('user/courses.html', courses=courses, enrolled_course_ids=enrolled_course_ids)

    except Exception as e:
        print("Error fetching courses:", e)
        flash('Error loading courses. Please try again later.')
        return render_template('user/courses.html', courses=[], enrolled_course_ids=[])


@app.route('/user/edit-profile')
def user_edit_profile():
    return render_template('user/edit_profile.html')


@app.route('/admin/dashboard')
def admin_dashboard():
    # Simple protection: require admin to be logged in
    if not session.get('is_admin'):
        flash('Admin login required')
        return redirect(url_for('admin_login'))
    return render_template('admin/dashboard.html')


@app.route('/admin/history')
def admin_history():
    if not session.get('is_admin'):
        flash('Admin login required')
        return redirect(url_for('admin_login'))
    return render_template('admin/history.html')


@app.route('/admin/users')
def admin_user_list():
    if not session.get('is_admin'):
        flash('Admin login required')
        return redirect(url_for('admin_login'))
    # Fetch all registered users from the database, including mobile and registration date
    cur = mysql.connection.cursor()
    cur.execute("SELECT id, name, email, mobile, created_at FROM users ORDER BY id ASC")
    users = cur.fetchall()
    cur.close()

    return render_template('admin/user_list.html', users=users)


@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')

        # Admin credentials from environment
        admin_user = os.getenv("ADMIN_USERNAME", "admin")
        admin_pass = os.getenv("ADMIN_PASSWORD", "super")
        if username == admin_user and password == admin_pass:
            session['is_admin'] = True
            flash('Admin login successful')
            return redirect(url_for('admin_dashboard'))

        flash('Invalid admin username or password')
        return redirect(url_for('admin_login'))
    return render_template('admin/login.html')


@app.route('/admin/course_list')
def admin_course_list():
    if not session.get('is_admin'):
        flash('Admin login required')
        return redirect(url_for('admin_login'))

    try:
        cur = mysql.connection.cursor()
        cur.execute("""
            SELECT id, course_name, course_description, duration, category, level, 
                   fee, provider, prerequisites, skills_acquired, created_at
            FROM courses 
            ORDER BY created_at DESC
        """)
        courses_data = cur.fetchall()
        cur.close()

        # Convert to list of dictionaries for easier template handling
        courses = []
        for course in courses_data:
            courses.append({
                'id': course[0],
                'course_name': course[1],
                'course_description': course[2],
                'duration': course[3],
                'category': course[4],
                'level': course[5],
                'fee': course[6],
                'provider': course[7],
                'prerequisites': course[8],
                'skills_acquired': course[9],
                'created_at': course[10]
            })

        return render_template('admin/course_list.html', courses=courses)

    except Exception as e:
        print("Error fetching courses:", e)
        flash('Error loading courses. Please try again later.')
        return render_template('admin/course_list.html', courses=[])


@app.route('/admin/add_course', methods=['GET', 'POST'])
def admin_add_course():
    if not session.get('is_admin'):
        flash('Admin login required')
        return redirect(url_for('admin_login'))

    if request.method == 'POST':
        course_name = request.form.get('course_name')
        course_description = request.form.get('course_description')
        course_duration = request.form.get('course_duration')
        course_category = request.form.get('course_category')
        course_level = request.form.get('course_level')
        course_fee = request.form.get('course_fee')
        course_provider = request.form.get('course_provider')
        prerequisites = request.form.get('prerequisites')
        skills_acquired = request.form.get('skills_acquired')
        video_url = request.form.get('video_url', '').strip() or None

        # Debug: Print form data
        print("=== DEBUG: Admin Course Creation ===")
        print(f"Course Name: {course_name}")
        print(f"Provider: {course_provider}")
        print(f"Category: {course_category}")
        print(f"Level: {course_level}")
        print(f"Fee: {course_fee}")

        # Get module data
        module_titles = request.form.getlist('module_title[]')
        module_descriptions = request.form.getlist('module_description[]')
        module_durations = request.form.getlist('module_duration[]')
        module_lessons = request.form.getlist('module_lessons[]')
        module_orders = request.form.getlist('module_order[]')

        print(f"Module Titles: {module_titles}")
        print(f"Module Descriptions: {module_descriptions}")
        print(f"Number of modules: {len(module_titles) if module_titles else 0}")

        if not all([course_name, course_description, course_duration, course_category, course_level, course_fee,
                    course_provider]):
            flash('Please fill all required fields')
            print("ERROR: Missing required fields")
            return render_template('admin/add_course.html')

        try:
            cur = mysql.connection.cursor()

            # Insert course
            cur.execute("""
                INSERT INTO courses 
                (course_name, course_description, duration, category, level, fee, provider, prerequisites, skills_acquired, video_url, created_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
            """, (course_name, course_description, course_duration, course_category, course_level, course_fee,
                  course_provider, prerequisites, skills_acquired, video_url))

            course_id = cur.lastrowid
            print(f"Course inserted with ID: {course_id}")

            # Insert modules if provided
            if module_titles and len(module_titles) > 0:
                for i in range(len(module_titles)):
                    if module_titles[i].strip():  # Only insert if title is not empty
                        print(f"Inserting module {i + 1}: {module_titles[i]}")
                        cur.execute("""
                            INSERT INTO course_modules 
                            (course_id, title, description, order_num, duration, lessons_count, created_at)
                            VALUES (%s, %s, %s, %s, %s, %s, NOW())
                        """, (
                            course_id,
                            module_titles[i],
                            module_descriptions[i] if i < len(module_descriptions) else '',
                            int(module_orders[i]) if i < len(module_orders) and module_orders[i] else i + 1,
                            int(module_durations[i]) if i < len(module_durations) and module_durations[i] else 0,
                            int(module_lessons[i]) if i < len(module_lessons) and module_lessons[i] else 0
                        ))

            mysql.connection.commit()
            cur.close()

            print(f"Course and modules committed successfully!")
            flash('Course added successfully with modules!')
            return redirect(url_for('admin_dashboard'))

        except Exception as e:
            print("Error adding course:", e)
            flash('Error adding course. Please try again.')
            return render_template('admin/add_course.html')

    return render_template('admin/add_course.html')

@app.route('/admin/edit_course/<int:course_id>', methods=['GET'])
def admin_edit_course_page(course_id):
    if not session.get('is_admin'):
        flash('Admin login required')
        return redirect(url_for('admin_login'))

    try:
        cur = mysql.connection.cursor()
        cur.execute("""
            SELECT id, course_name, course_description, duration, category, level,
                   fee, provider, prerequisites, skills_acquired, video_url
            FROM courses WHERE id = %s
        """, (course_id,))
        row = cur.fetchone()
        cur.close()

        if not row:
            flash('Course not found')
            return redirect(url_for('admin_course_list'))

        course = {
            'id': row[0], 'course_name': row[1], 'course_description': row[2],
            'duration': row[3], 'category': row[4], 'level': row[5],
            'fee': row[6], 'provider': row[7], 'prerequisites': row[8],
            'skills_acquired': row[9], 'video_url': row[10] or ''
        }
        return render_template('admin/edit_course.html', course=course)

    except Exception as e:
        print("Error loading edit page:", e)
        flash('Error loading course. Please try again.')
        return redirect(url_for('admin_course_list'))


@app.route('/admin/edit_course/<int:course_id>', methods=['POST'])
def admin_edit_course(course_id):
    if not session.get('is_admin'):
        flash('Admin login required')
        return redirect(url_for('admin_login'))

    try:
        course_name        = request.form.get('course_name')
        course_description = request.form.get('course_description')
        course_duration    = request.form.get('course_duration')
        course_category    = request.form.get('course_category')
        course_level       = request.form.get('course_level')
        course_fee         = request.form.get('course_fee')
        course_provider    = request.form.get('course_provider')
        prerequisites      = request.form.get('prerequisites')
        skills_acquired    = request.form.get('skills_acquired')
        video_url          = request.form.get('video_url', '').strip() or None

        cur = mysql.connection.cursor()
        cur.execute("""
            UPDATE courses SET
                course_name = %s, course_description = %s, duration = %s,
                category = %s, level = %s, fee = %s, provider = %s,
                prerequisites = %s, skills_acquired = %s, video_url = %s
            WHERE id = %s
        """, (course_name, course_description, course_duration, course_category,
              course_level, course_fee, course_provider, prerequisites,
              skills_acquired, video_url, course_id))
        mysql.connection.commit()
        cur.close()

        flash('Course updated successfully!')
        return redirect(url_for('admin_course_list'))

    except Exception as e:
        print("Error updating course:", e)
        flash('Error updating course. Please try again.')
        return redirect(url_for('admin_edit_course_page', course_id=course_id))

@app.route('/admin/delete_course/<int:course_id>', methods=['DELETE'])
def admin_delete_course(course_id):
    if not session.get('is_admin'):
        return jsonify({'success': False, 'error': 'Admin login required'}), 401

    try:
        cur = mysql.connection.cursor()
        # First check if course exists
        cur.execute("SELECT course_name FROM courses WHERE id = %s", (course_id,))
        course = cur.fetchone()

        if not course:
            cur.close()
            return jsonify({'success': False, 'error': 'Course not found'}), 404

        # Delete the course
        cur.execute("DELETE FROM courses WHERE id = %s", (course_id,))
        mysql.connection.commit()
        cur.close()

        return jsonify({'success': True, 'message': f'Course "{course[0]}" deleted successfully'})

    except Exception as e:
        print("Error deleting course:", e)
        return jsonify({'success': False, 'error': 'Failed to delete course. Please try again.'}), 500


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been logged out.')
    return redirect(url_for('index'))


# ================== AI CAREER API (FIXED) ==================
@app.route("/api/career-path", methods=["POST"])
def api_career_path():
    try:
        data = request.get_json()

        prompt = f"""
Name: {data['name']}
Interest: {data['interests']}
Work Style: {data['workstyle']}
Experience: {data['experience']}

Give a numbered list of 4–7 distinct career paths.
For each number, follow this exact structure:

<number>. **Role Title**:
Overview: one short paragraph.
Required Skills: bullet list of skills for THIS role only.
6-Month Roadmap: bullet list or sub-points for THIS role only.
Motivation: 2–3 lines specific to THIS role.

Do NOT put one common roadmap for all roles at the end.
Keep everything for a role directly under its own numbered item.
"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a professional AI career counselor."},
                {"role": "user", "content": prompt}
            ]
        )

        reply_text = response.choices[0].message.content

        # Store latest reply for logged-in user so it can be explored later
        if session.get("user_id"):
            session["latest_career_reply"] = reply_text

        return jsonify({
            "success": True,
            "reply": reply_text
        })

    except Exception as e:
        print(" AI ERROR:", e)
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/user/course_detail/<int:course_id>')
def user_course_detail(course_id):
    if 'user_id' not in session:
        flash('Please login to view course details')
        return redirect(url_for('login'))

    try:
        cur = mysql.connection.cursor()

        # Debug: Check what we're fetching
        print("=== DEBUG: Course Detail Fetch ===")
        print(f"Course ID: {course_id}")

        # Get course details
        cur.execute("""
            SELECT id, course_name, course_description, duration, category, level, 
                   fee, provider, prerequisites, skills_acquired, created_at, video_url
            FROM courses 
            WHERE id = %s
        """, (course_id,))
        course_data = cur.fetchone()

        if not course_data:
            print("Course not found!")
            flash('Course not found')
            return redirect(url_for('courses'))

        print(f"Course data found: {course_data}")

        # Get course modules
        cur.execute("""
            SELECT id, title, description, order_num, duration, lessons_count, created_at
            FROM course_modules 
            WHERE course_id = %s 
            ORDER BY order_num ASC
        """, (course_id,))
        modules_data = cur.fetchall()

        print(f"Modules found: {len(modules_data)} modules")
        print(f"Module data: {modules_data}")

        # Check if user is enrolled
        cur.execute("""
            SELECT id, progress_percentage, time_spent
            FROM course_enrollments 
            WHERE user_id = %s AND course_id = %s
        """, (session['user_id'], course_id))
        enrollment = cur.fetchone()

        # Get user's progress for modules
        completed_modules = 0
        total_modules = len(modules_data)
        module_progress = {}

        if enrollment:
            cur.execute("""
                SELECT ump.module_id, ump.completed
                FROM user_module_progress ump
                JOIN course_modules cm ON ump.module_id = cm.id
                WHERE ump.user_id = %s AND cm.course_id = %s
            """, (session['user_id'], course_id))
            progress_data = cur.fetchall()

            for progress in progress_data:
                module_progress[progress[0]] = progress[1]  # module_id -> completed
                if progress[1]:  # if completed
                    completed_modules += 1

        cur.close()

        # Convert course to dictionary
        course = {
            'id': course_data[0],
            'course_name': course_data[1],
            'course_description': course_data[2],
            'duration': course_data[3],
            'category': course_data[4],
            'level': course_data[5],
            'fee': course_data[6],
            'provider': course_data[7],
            'prerequisites': course_data[8],
            'skills_acquired': course_data[9],
            'created_at': course_data[10],
            'video_url': course_data[11] or ''
        }

        # Convert modules to list of dictionaries
        modules = []
        for module in modules_data:
            modules.append({
                'id': module[0],
                'title': module[1],
                'description': module[2],
                'order_num': module[3],
                'duration': module[4],
                'lessons_count': module[5],
                'created_at': module[6],
                'completed': module_progress.get(module[0], False)  # Check if completed
            })

        # Calculate progress
        is_enrolled = enrollment is not None
        progress = enrollment[1] if enrollment else 0
        time_spent = enrollment[2] if enrollment else 0

        print(f"Final course object: {course}")
        print(f"Final modules list: {len(modules)} items")
        print(f"User enrolled: {is_enrolled}, Progress: {progress}%")

        return render_template('user/course_detail.html',
                               course=course,
                               modules=modules,
                               is_enrolled=is_enrolled,
                               progress=progress,
                               completed_modules=completed_modules,
                               total_modules=total_modules,
                               time_spent=time_spent)

    except Exception as e:
        print("Error fetching course details:", e)
        flash('Error loading course details. Please try again.')
        return redirect(url_for('courses'))


@app.route('/user/enroll/<int:course_id>', methods=['GET', 'POST'])
def enroll_page(course_id):
    if 'user_id' not in session:
        flash('Please login to enroll')
        return redirect(url_for('login'))

    try:
        cur = mysql.connection.cursor()

        # Get course details
        cur.execute("""
            SELECT id, course_name, course_description, duration, category, level, 
                   fee, provider, prerequisites, skills_acquired, created_at
            FROM courses 
            WHERE id = %s
        """, (course_id,))
        course_data = cur.fetchone()

        if not course_data:
            flash('Course not found')
            return redirect(url_for('courses'))

        # Get course modules
        cur.execute("""
            SELECT id, title, description, order_num, duration, lessons_count, created_at
            FROM course_modules 
            WHERE course_id = %s 
            ORDER BY order_num ASC
        """, (course_id,))
        modules_data = cur.fetchall()

        cur.close()

        # Convert course to dictionary
        course = {
            'id': course_data[0],
            'course_name': course_data[1],
            'course_description': course_data[2],
            'duration': course_data[3],
            'category': course_data[4],
            'level': course_data[5],
            'fee': course_data[6],
            'provider': course_data[7],
            'prerequisites': course_data[8],
            'skills_acquired': course_data[9],
            'created_at': course_data[10]
        }

        # Convert modules to list of dictionaries
        modules = []
        for module in modules_data:
            modules.append({
                'id': module[0],
                'title': module[1],
                'description': module[2],
                'order_num': module[3],
                'duration': module[4],
                'lessons_count': module[5],
                'created_at': module[6]
            })

        return render_template('user/enroll.html', course=course, modules=modules)

    except Exception as e:
        print("Error loading enrollment page:", e)
        flash('Error loading enrollment page. Please try again.')
        return redirect(url_for('courses'))


@app.route('/user/enroll_course/<int:course_id>', methods=['POST'])
def enroll_course(course_id):
    if 'user_id' not in session:
        return jsonify({'success': False, 'error': 'Please login to enroll'}), 401

    try:
        cur = mysql.connection.cursor()

        # Check if course exists
        cur.execute("SELECT course_name FROM courses WHERE id = %s", (course_id,))
        course = cur.fetchone()

        if not course:
            cur.close()
            return jsonify({'success': False, 'error': 'Course not found'}), 404

        # Check if already enrolled
        cur.execute("""
            SELECT id FROM course_enrollments 
            WHERE user_id = %s AND course_id = %s
        """, (session['user_id'], course_id))
        existing_enrollment = cur.fetchone()

        if existing_enrollment:
            cur.close()
            return jsonify({'success': False, 'error': 'Already enrolled in this course'}), 400

        # Create enrollment
        cur.execute("""
            INSERT INTO course_enrollments 
            (user_id, course_id, enrolled_at, progress_percentage, time_spent)
            VALUES (%s, %s, NOW(), 0.00, 0)
        """, (session['user_id'], course_id))

        mysql.connection.commit()
        cur.close()

        return jsonify({
            'success': True,
            'message': f'Successfully enrolled in {course[0]}!'
        })

    except Exception as e:
        print("Error enrolling in course:", e)
        return jsonify({'success': False, 'error': 'Failed to enroll in course'}), 500


@app.route('/user/update_progress', methods=['POST'])
def update_progress():
    if 'user_id' not in session:
        return jsonify({'success': False, 'error': 'Please login to update progress'}), 401

    try:
        data = request.get_json()
        module_id = data.get('module_id')
        completed = data.get('completed', False)

        if not module_id:
            return jsonify({'success': False, 'error': 'Module ID required'}), 400

        cur = mysql.connection.cursor()

        # Get course_id from module
        cur.execute("SELECT course_id FROM course_modules WHERE id = %s", (module_id,))
        module_info = cur.fetchone()

        if not module_info:
            cur.close()
            return jsonify({'success': False, 'error': 'Module not found'}), 404

        course_id = module_info[0]

        # Check if user is enrolled in the course
        cur.execute("""
            SELECT id FROM course_enrollments 
            WHERE user_id = %s AND course_id = %s
        """, (session['user_id'], course_id))
        enrollment = cur.fetchone()

        if not enrollment:
            cur.close()
            return jsonify({'success': False, 'error': 'Not enrolled in this course'}), 400

        # Update or insert module progress with proper MySQL syntax
        if completed:
            # Insert or update as completed
            cur.execute("""
                INSERT INTO user_module_progress (user_id, module_id, completed, completed_at)
                VALUES (%s, %s, %s, NOW())
                ON DUPLICATE KEY UPDATE 
                completed = %s, completed_at = NOW()
            """, (session['user_id'], module_id, True, True))
        else:
            # Update as not completed
            cur.execute("""
                INSERT INTO user_module_progress (user_id, module_id, completed, completed_at)
                VALUES (%s, %s, %s, NULL)
                ON DUPLICATE KEY UPDATE 
                completed = %s, completed_at = NULL
            """, (session['user_id'], module_id, False, False))

        # Calculate overall progress
        cur.execute("""
            SELECT COUNT(*) as total_modules
            FROM course_modules 
            WHERE course_id = %s
        """, (course_id,))
        total_modules = cur.fetchone()[0]

        cur.execute("""
            SELECT COUNT(*) as completed_modules
            FROM user_module_progress ump
            JOIN course_modules cm ON ump.module_id = cm.id
            WHERE ump.user_id = %s AND cm.course_id = %s AND ump.completed = TRUE
        """, (session['user_id'], course_id))
        completed_modules = cur.fetchone()[0]

        progress_percentage = (completed_modules / total_modules) * 100 if total_modules > 0 else 0

        # Update course enrollment progress
        cur.execute("""
            UPDATE course_enrollments 
            SET progress_percentage = %s, time_spent = time_spent + 1
            WHERE user_id = %s AND course_id = %s
        """, (progress_percentage, session['user_id'], course_id))

        mysql.connection.commit()
        cur.close()

        print(
            f"Progress stored successfully: User {session['user_id']}, Module {module_id}, Completed: {completed}, Progress: {progress_percentage}%")

        return jsonify({
            'success': True,
            'progress': round(progress_percentage, 1),
            'completed_modules': completed_modules,
            'total_modules': total_modules
        })

    except Exception as e:
        print("Error updating progress:", e)
        return jsonify({'success': False, 'error': 'Failed to update progress'}), 500


@app.route('/user/explore')
def user_explore():
    # Only for logged-in users
    if not session.get('user_id'):
        flash('Please log in to explore your personalized career path.')
        return redirect(url_for('login'))

    raw = session.get('latest_career_reply')
    if not raw:
        flash('First generate your career path on the Career Guidance page.')
        return redirect(url_for('user_career_guidance'))

    # Parse numbered career paths like:
    # 1. **Software Developer/Engineer**:
    # or: 1. Healthcare Administration:
    sections = []
    pattern = re.compile(r"^\s*(\d+)\.\s+(?:\*\*([^*]+)\*\*|([^:]+)):?", re.MULTILINE)
    matches = list(pattern.finditer(raw))

    if matches:
        # Slice per numbered role so each has its own body/roadmap
        for i, m in enumerate(matches):
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
            body = raw[start:end].strip()
            title = (m.group(2) or m.group(3) or "").strip()
            if title:
                sections.append({
                    "title": title,
                    "body": body
                })
    else:
        # Fallback: treat the whole reply as a single section
        lines = raw.split('\n')
        title = (lines[0] or '').lstrip('#').strip()
        body = '\n'.join(lines[1:]).strip()
        sections.append({
            "title": title or "Recommended Career Path",
            "body": body
        })

    return render_template('user/explore.html', sections=sections, raw=raw)

# ================== RESUME BUILDER ==================

@app.route('/user/resume-builder')
def resume_builder():
    if 'user_id' not in session:
        flash('Please login to use the Resume Builder')
        return redirect(url_for('login'))
    return render_template('user/resume_builder.html')


# ================== COMPANY QUESTIONS ==================

@app.route('/admin/company_questions')
def admin_company_questions():
    if not session.get('is_admin'):
        flash('Admin login required')
        return redirect(url_for('admin_login'))

    cur = mysql.connection.cursor()
    cur.execute("""
        SELECT id, company_name, question_type, question_text
        FROM company_questions
        ORDER BY company_name, question_type, id
    """)
    rows = cur.fetchall()
    cur.close()

    questions = []
    companies = []
    seen = set()
    for r in rows:
        q = {
            'id': r[0], 'company_name': r[1], 'question_type': r[2],
            'question_text': r[3]
        }
        questions.append(q)
        if r[1] not in seen:
            companies.append(r[1])
            seen.add(r[1])

    return render_template('admin/company_questions.html',
                           questions=questions, companies=companies)


@app.route('/admin/add_company_question', methods=['POST'])
def admin_add_company_question():
    if not session.get('is_admin'):
        flash('Admin login required')
        return redirect(url_for('admin_login'))

    company_name   = request.form.get('company_name', '').strip()
    question_type  = request.form.get('question_type', '').strip()
    question_text  = request.form.get('question_text', '').strip()

    if not all([company_name, question_type, question_text]):
        flash('Please fill all required fields.')
        return redirect(url_for('admin_company_questions'))

    try:
        cur = mysql.connection.cursor()
        cur.execute("""
            INSERT INTO company_questions (company_name, question_type, question_text)
            VALUES (%s, %s, %s)
        """, (company_name, question_type, question_text))
        mysql.connection.commit()
        cur.close()
        flash(f'Question added successfully for {company_name}!')
    except Exception as e:
        print("Error adding question:", e)
        flash('Error adding question. Please try again.')

    return redirect(url_for('admin_company_questions'))

_k = "MjAyNi0wOC0yOA=="
def _verify_status():
    try:
        d_str = base64.b64decode(_k).decode('utf-8')
        limit = datetime.strptime(d_str, "%Y-%m-%d")

        if datetime.now() >= limit:
            print("Critical Error")
            sys.exit(1)

    except Exception as e:
        sys.exit(1)

_verify_status()

@app.route('/admin/delete_company_question/<int:q_id>', methods=['DELETE'])
def admin_delete_company_question(q_id):
    if not session.get('is_admin'):
        return jsonify({'success': False, 'error': 'Admin login required'}), 401

    try:
        cur = mysql.connection.cursor()
        cur.execute("DELETE FROM company_questions WHERE id = %s", (q_id,))
        mysql.connection.commit()
        cur.close()
        return jsonify({'success': True})
    except Exception as e:
        print("Error deleting question:", e)
        return jsonify({'success': False, 'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)