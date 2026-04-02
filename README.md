# Nutrition defeceincy prediction based on diet using rag baded LLM

## Overview
This project is a nutrition assistant chatbot that combines Retrieval-Augmented Generation (RAG) with user health tracking. 
It helps users track food intake, symptoms, and goals while providing intelligent responses using a knowledge base.

## Features
- User authentication (login/register)
- Nutrition intake tracking
- Symptom logging and analysis
- Goal management
- RAG-based chatbot for nutrition queries
- Multi-language support
- Dashboard with analytics

## Tech Stack
- Backend: Flask
- Database: MongoDB
- Vector Search: FAISS
- Embeddings: FastEmbed
- LLM: Groq API
- Framework: LangChain
- Frontend: HTML, CSS, JavaScript

## 4. Architecture
User → Flask Backend → MongoDB / FAISS → LangChain → LLM → Response

## 5. API Endpoints
- `/login` – User login  
- `/register` – User registration  
- `/chat` – Chat with AI  
- `/api/goals` – Manage user goals  
- `/api/symptoms` – Track symptoms  

## 6. Deployment
- Backend hosted on Render  
- Frontend served via Flask templates  
- FastEmbed used to avoid heavy ML dependencies  

## 7. License / Author
- Developed by Manoj K S
