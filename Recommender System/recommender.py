import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_and_preprocess_data(filepath):
    df = pd.read_csv(filepath)

# def load_and_preprocess_data(filepath):
#     df = pd.read_csv("Zomato_Kolkata_Restaurants.csv")

    required_cols = ['Name', 'Area', 'Cuisines', 'AverageCost', 'Dinner Ratings', 'Delivery Ratings', 'IsHomeDelivery', 'isTakeaway', 'isIndoorSeating', 'isVegOnly', 'KnownFor', 'PopularDishes', 'PeopleKnownFor']
    for col in required_cols:
        if col not in df.columns:
            print(f"Warning: Column '{col}' not found in the dataset. Adding placeholder column.")
            df[col] = None

    text_cols = ['KnownFor', 'PopularDishes', 'PeopleKnownFor']
    for col in text_cols:
        df[col] = df[col].fillna('')
        df[col] = df[col].astype(str)

    df['combined_features'] = df.apply(
        lambda row: ' '.join([
            str(row['Cuisines']),
            str(row['Area']),
            str(row['KnownFor']),
            str(row['PopularDishes']),
            str(row['PeopleKnownFor'])
        ]), axis=1
    )

    rating_cols = ['Dinner Ratings', 'Delivery Ratings', 'AverageCost']
    for col in rating_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['Dinner Ratings'] = df['Dinner Ratings'].fillna(df['Dinner Ratings'].mean())
    df['Delivery Ratings'] = df['Delivery Ratings'].fillna(df['Delivery Ratings'].mean())

    return df

class ZomatoRecommender:
    def __init__(self, df):
        """
        Initializes the recommender with the dataset and pre-computes the TF-IDF matrix.
        """
        self.df = df
        self.tfidf_vectorizer = TfidfVectorizer(stop_words='english')
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.df['combined_features'])
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

    def get_recommendations_by_preferences(self, area=None, cuisines=None, veg_only=None, max_cost=None, min_rating=None, home_delivery=None, takeaway=None, sort_by='rating', n=10):
        filtered_df = self.df.copy()

        if area:
            filtered_df = filtered_df[filtered_df['Area'].str.contains(area, case=False, na=False)]

        if cuisines:
            cuisine_list = [c.strip().lower() for c in cuisines.split(',')]
            mask = filtered_df['Cuisines'].apply(
                lambda x: any(c in str(x).lower() for c in cuisine_list) if pd.notna(x) else False
            )
            filtered_df = filtered_df[mask]

        if veg_only is not None:
            filtered_df = filtered_df[filtered_df['isVegOnly'] == (1 if veg_only else 0)]

        if home_delivery is not None:
            filtered_df = filtered_df[filtered_df['IsHomeDelivery'] == (1 if home_delivery else 0)]

        if takeaway is not None:
            filtered_df = filtered_df[filtered_df['isTakeaway'] == (1 if takeaway else 0)]

        if max_cost:
            filtered_df = filtered_df[filtered_df['AverageCost'] <= max_cost]

        if min_rating:
            filtered_df['combined_rating'] = filtered_df[['Dinner Ratings', 'Delivery Ratings']].mean(axis=1)
            filtered_df = filtered_df[filtered_df['combined_rating'] >= min_rating]

        if 'combined_rating' in filtered_df.columns:
            filtered_df = filtered_df.drop(columns=['combined_rating'])

        if sort_by == 'rating':
            filtered_df['max_rating'] = filtered_df[['Dinner Ratings', 'Delivery Ratings']].max(axis=1)
            filtered_df = filtered_df.sort_values(by='max_rating', ascending=False)
            filtered_df = filtered_df.drop(columns=['max_rating'])
        elif sort_by == 'cost':
            filtered_df = filtered_df.sort_values(by='AverageCost', ascending=True)
        elif sort_by == 'delivery_rating':
            filtered_df = filtered_df.sort_values(by='Delivery Ratings', ascending=False)
        else:
            filtered_df = filtered_df.sort_values(by='Dinner Ratings', ascending=False)

        return filtered_df.head(n)

if __name__ == "__main__":
    try:
        data = load_and_preprocess_data('Zomato_Kolkata_Cleaned.csv')
        print(f"Dataset loaded successfully with {data.shape[0]} restaurants.")
    except FileNotFoundError:
        print("Error: The file 'Zomato_Kolkata_Cleaned.csv' was not found. Please check the path.")
        exit()

    recommender = ZomatoRecommender(data)

    print("\nWelcome to the Zomato Recommendation System\n")
    while True:
        print("\n\nMain Menu\n")
        print("1. Get recommendations by preferences.")
        print("0. Exit.")

        choice = input("Enter your choice (1 or 0): ")

        if choice == '0':
            print("Thank you for using the recommendation system. Goodbye!")
            break

        elif choice == '1':
            print("\nRecommendation by Preferences")
            area = input("Enter area (e.g., 'Park Street', 'Ballygunge') or press Enter to skip: ")
            cuisines = input("Enter cuisines (comma-separated, e.g., 'Biryani, Chinese') or press Enter to skip: ")
            veg = input("Pure vegetarian only? (yes/no): ").strip().lower()
            veg_only = None if veg not in ['yes', 'no'] else veg == 'yes'

            cost_input = input("Enter maximum average cost (e.g., 500) or press Enter to skip: ")
            max_cost = int(cost_input) if cost_input.isdigit() else None

            rating_input = input("Enter minimum rating (e.g., 4.0) or press Enter to skip: ")
            min_rating = float(rating_input) if rating_input.replace('.', '').isdigit() else None

            hd_input = input("Home delivery required? (yes/no): ").strip().lower()
            home_delivery = None if hd_input not in ['yes', 'no'] else hd_input == 'yes'

            takeaway_input = input("Takeaway required? (yes/no): ").strip().lower()
            takeaway = None if takeaway_input not in ['yes', 'no'] else takeaway_input == 'yes'

            sort_choice = input("Sort by (rating/cost/delivery_rating) or press Enter for 'rating': ").strip().lower()
            sort_by = sort_choice if sort_choice in ['rating', 'cost', 'delivery_rating'] else 'rating'

            n_input = input("Number of recommendations (default 10): ")
            n = int(n_input) if n_input.isdigit() else 10

            recommendations = recommender.get_recommendations_by_preferences(
                area = area if area else None,
                cuisines = cuisines if cuisines else None,
                veg_only = veg_only,
                max_cost = max_cost,
                min_rating = min_rating,
                home_delivery = home_delivery,
                takeaway = takeaway,
                sort_by = sort_by,
                n = n
            )

            if recommendations.empty:
                print("No restaurants found matching your criteria. Try broadening your filters.")
            else:
                print(f"\nFound {len(recommendations)} recommendations:")
                print(recommendations[['Name', 'Area', 'Cuisines', 'AverageCost', 'Dinner Ratings', 'Delivery Ratings']].to_string(index=False))

        else:
            print("Invalid choice. Please enter a number from 0 to 4.")





