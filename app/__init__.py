from flask import Flask

def create_app():
    app = Flask(__name__)
    
    from .routes import main               #This imports the routes (URLs and their logic) from a file called routes.py (which is in the same folder — that’s what the dot . means).
    app.register_blueprint(main)            
    
    return app