#!/usr/bin/env python3
"""
Simple PKL College Recommendation Model
Creates a machine learning model for college recommendations and saves it to PKL format.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

class SimplePKLModel:
    def __init__(self):
        self.model = None
        self.branch_encoder = LabelEncoder()
        self.college_encoder = LabelEncoder()
        self.reservation_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        self.cutoff_data = None
        self.is_trained = False

    def load_cutoff_data(self):
        """Load cutoff data from new CSV files"""
        print("Loading cutoff data from 2024.csv, 2025.csv, 20252.csv, 20253.csv...")

        csv_files = ['2024.csv', '2025.csv', '20252.csv', '20253.csv']
        all_data = []

        for csv_file in csv_files:
            try:
                if os.path.exists(csv_file):
                    df = pd.read_csv(csv_file, encoding='utf-8')
                    print(f"Loaded {len(df)} records from {csv_file}")
                    all_data.append(df)
                else:
                    print(f"Warning: {csv_file} not found, skipping...")
            except Exception as e:
                print(f"Error loading {csv_file}: {e}")

        if not all_data:
            print("No cutoff data available!")
            return False

        # Combine all data
        self.cutoff_data = pd.concat(all_data, ignore_index=True)

        # Clean the data
        self.cutoff_data = self.cutoff_data.dropna(subset=['course_name', 'institute_name', 'reservation', 'percentile', 'rank'])

        print(f"Total records loaded: {len(self.cutoff_data)}")
        print(f"Unique colleges: {self.cutoff_data['institute_name'].nunique()}")
        print(f"Unique branches: {self.cutoff_data['course_name'].nunique()}")
        print(f"Unique reservations: {self.cutoff_data['reservation'].nunique()}")

        return True
    
    def prepare_training_data(self):
        """Prepare training data from cutoff data"""
        if self.cutoff_data is None or self.cutoff_data.empty:
            if not self.load_cutoff_data():
                return None

        training_data = []

        for _, row in self.cutoff_data.iterrows():
            branch = row['course_name']
            college = row['institute_name']
            reservation = row['reservation']
            percentile = row['percentile']
            rank = row['rank']

            if pd.isna(percentile) or pd.isna(rank) or not branch or not college or not reservation:
                continue

            # Create training samples with different student profiles
            student_percentiles = [percentile + i for i in range(0, 15, 3)]  # 0-12% above cutoff
            student_ranks = [max(1, rank - i*2000) for i in range(0, 15, 3)]  # Better ranks

            for student_pct, student_rank in zip(student_percentiles, student_ranks):
                if student_pct > 100:
                    student_pct = 100

                # Calculate scores
                admission_prob = min(1.0, (student_pct - percentile + 10) / 20)
                admission_prob = max(0.0, admission_prob)
                quality_score = percentile / 100.0
                overall_score = (0.6 * admission_prob) + (0.4 * quality_score)

                training_data.append({
                    'branch': branch,
                    'college': college,
                    'reservation': reservation,
                    'student_percentile': student_pct,
                    'student_rank': student_rank,
                    'college_percentile': percentile,
                    'college_rank': rank,
                    'overall_score': overall_score
                })

        return pd.DataFrame(training_data)
    
    def train_model(self):
        """Train the model"""
        df = self.prepare_training_data()
        if df is None or df.empty:
            print("No training data available!")
            return False

        print(f"Prepared {len(df)} training samples")

        # Encode categorical variables
        df['branch_encoded'] = self.branch_encoder.fit_transform(df['branch'])
        df['college_encoded'] = self.college_encoder.fit_transform(df['college'])
        df['reservation_encoded'] = self.reservation_encoder.fit_transform(df['reservation'])

        # Prepare features and target (now including reservation)
        X = df[['branch_encoded', 'student_percentile', 'student_rank', 'reservation_encoded']].values
        y = df['overall_score'].values

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Train Random Forest model
        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.model.fit(X_scaled, y)

        # Calculate R² score
        y_pred = self.model.predict(X_scaled)
        r2 = self.model.score(X_scaled, y)

        print(f"Model trained successfully!")
        print(f"R² Score: {r2:.4f}")
        print(f"Feature importances:")
        print(f"  Branch: {self.model.feature_importances_[0]:.4f}")
        print(f"  Percentile: {self.model.feature_importances_[1]:.4f}")
        print(f"  Rank: {self.model.feature_importances_[2]:.4f}")
        print(f"  Reservation: {self.model.feature_importances_[3]:.4f}")

        self.is_trained = True
        return True
    
    def save_pkl_model(self, filename='college_model.pkl'):
        """Save model data to PKL file"""
        if not self.is_trained:
            print("Model not trained yet!")
            return False

        # Prepare all model data for saving
        model_data = {
            'model': self.model,
            'branch_encoder': self.branch_encoder,
            'college_encoder': self.college_encoder,
            'reservation_encoder': self.reservation_encoder,
            'scaler': self.scaler,
            'feature_importances': self.model.feature_importances_,
            'is_trained': self.is_trained
        }

        # Save everything to a single PKL file
        joblib.dump(model_data, filename)

        print(f"Model saved to {filename}")
        print(f"Available branches: {len(self.branch_encoder.classes_)}")
        print(f"Available colleges: {len(self.college_encoder.classes_)}")
        print(f"Available reservations: {len(self.reservation_encoder.classes_)}")
        return True
    
    def load_pkl_model(self, filename='college_model.pkl'):
        """Load model from PKL file"""
        try:
            model_data = joblib.load(filename)

            # Load all components
            self.model = model_data['model']
            self.branch_encoder = model_data['branch_encoder']
            self.college_encoder = model_data['college_encoder']
            self.reservation_encoder = model_data['reservation_encoder']
            self.scaler = model_data['scaler']
            self.feature_importances = model_data['feature_importances']
            self.is_trained = model_data['is_trained']

            print(f"Model loaded from {filename}")
            print(f"Available branches: {len(self.branch_encoder.classes_)}")
            print(f"Available colleges: {len(self.college_encoder.classes_)}")
            print(f"Available reservations: {len(self.reservation_encoder.classes_)}")
            return True

        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def predict_colleges(self, branch, jee_rank, cet_rank, reservation='GOPENS', top_n=15):
        """Predict college recommendations

        Args:
            branch: Course/branch name
            jee_rank: JEE Main rank
            cet_rank: CET rank
            reservation: Reservation category (e.g., 'GOPENS', 'GOPENH', 'EWS', 'OBC', 'SC', 'ST', etc.)
            top_n: Number of recommendations to return
        """
        if not self.is_trained:
            print("Model not trained or loaded!")
            return []

        # Convert ranks to percentiles
        jee_percentile = self.rank_to_percentile(jee_rank)
        cet_percentile = self.rank_to_percentile(cet_rank)

        # Use better percentile and rank
        student_percentile = max(jee_percentile, cet_percentile)
        student_rank = min(jee_rank, cet_rank)

        print(f"Student Profile:")
        print(f"  Branch: {branch}")
        print(f"  Reservation: {reservation}")
        print(f"  JEE Rank: {jee_rank} (Percentile: {jee_percentile:.2f}%)")
        print(f"  CET Rank: {cet_rank} (Percentile: {cet_percentile:.2f}%)")
        print(f"  Using: {student_percentile:.2f}% percentile, Rank {student_rank}")

        # Encode branch
        if branch not in self.branch_encoder.classes_:
            print(f"Branch '{branch}' not found in training data")
            print(f"Available branches: {list(self.branch_encoder.classes_[:10])}")
            return []

        branch_encoded = self.branch_encoder.transform([branch])[0]

        # Encode reservation
        if reservation not in self.reservation_encoder.classes_:
            print(f"Reservation category '{reservation}' not found in training data")
            print(f"Available reservation categories: {list(self.reservation_encoder.classes_)}")
            print(f"Defaulting to 'GOPENS'")
            reservation = 'GOPENS' if 'GOPENS' in self.reservation_encoder.classes_ else self.reservation_encoder.classes_[0]

        reservation_encoded = self.reservation_encoder.transform([reservation])[0]

        # Get predictions for all colleges
        college_scores = []

        print(f"🔍 Analyzing {len(self.college_encoder.classes_)} colleges...")

        for college_idx in range(len(self.college_encoder.classes_)):
            college_name = self.college_encoder.inverse_transform([college_idx])[0]

            # Create input with reservation
            X = np.array([[branch_encoded, student_percentile, student_rank, reservation_encoded]])
            X_scaled = self.scaler.transform(X)

            # Predict base score
            base_score = self.model.predict(X_scaled)[0]

            # Enhance scoring with additional factors
            # 1. College quality boost (based on name patterns)
            quality_boost = 0.0
            if any(keyword in college_name.upper() for keyword in ['IIT', 'NIT', 'BITS', 'IIIT']):
                quality_boost += 0.2
            elif any(keyword in college_name.upper() for keyword in ['GOVERNMENT', 'INSTITUTE', 'TECHNOLOGY', 'ENGINEERING']):
                quality_boost += 0.1

            # 2. Branch relevance boost
            branch_boost = 0.0
            if branch.upper() in college_name.upper():
                branch_boost += 0.1

            # 3. Location boost (major cities)
            location_boost = 0.0
            major_cities = ['MUMBAI', 'PUNE', 'DELHI', 'BANGALORE', 'CHENNAI', 'HYDERABAD', 'KOLKATA']
            if any(city in college_name.upper() for city in major_cities):
                location_boost += 0.05

            # Calculate final score
            final_score = base_score + quality_boost + branch_boost + location_boost
            final_score = min(1.0, final_score)  # Cap at 1.0

            college_scores.append((college_name, final_score))

        # Sort by score and return top N
        college_scores.sort(key=lambda x: x[1], reverse=True)
        return college_scores[:top_n]
    
    def rank_to_percentile(self, rank, total_candidates=1000000):
        """Convert rank to approximate percentile"""
        if rank is None or rank <= 0:
            return 0.0
        percentile = ((total_candidates - rank) / total_candidates) * 100
        return max(0.0, min(100.0, percentile))

    def get_available_reservations(self):
        """Get list of available reservation categories"""
        if not self.is_trained:
            print("Model not trained or loaded!")
            return []
        return list(self.reservation_encoder.classes_)

    def get_available_branches(self):
        """Get list of available branches"""
        if not self.is_trained:
            print("Model not trained or loaded!")
            return []
        return list(self.branch_encoder.classes_)

def main():
    """Main function to create and test the PKL model"""
    print("Creating Simple PKL College Recommendation Model")
    print("=" * 50)
    
    # Create model
    model = SimplePKLModel()
    
    # Train model
    if model.train_model():
        # Save PKL model
        model.save_pkl_model()
        
        # Test the model
        print("\n" + "=" * 30)
        print("TESTING THE MODEL")
        print("=" * 30)
        
        test_cases = [
            ("Computer Science and Engineering", 15000, 20000, "GOPENS"),
            ("Mechanical Engineering", 25000, 30000, "EWS"),
            ("Electronics and Telecommunication Engg", 10000, 15000, "GOPENS")
        ]

        for branch, jee_rank, cet_rank, reservation in test_cases:
            print(f"\n{'='*60}")
            print(f"Student: {branch}")
            print(f"JEE Rank: {jee_rank}, CET Rank: {cet_rank}, Reservation: {reservation}")
            print('='*60)
            recommendations = model.predict_colleges(branch, jee_rank, cet_rank, reservation=reservation, top_n=15)

            if recommendations:
                print("\nTop 15 recommendations:")
                for i, (college, score) in enumerate(recommendations, 1):
                    print(f"  {i:2d}. {college[:70]:<70} (Score: {score:.4f})")
            else:
                print("  No recommendations found")
    else:
        print("Failed to train model!")

if __name__ == "__main__":
    main()
