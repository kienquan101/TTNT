import mysql.connector
from mysql.connector import Error
from src.config import DB_CONFIG

def get_connection():
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except Error as err:
        print(f"[DB ERROR] {err}")
        raise