"""Example consumer for Student 3: read a meal record exported by Module 2."""
import json
with open("makanlens_latest_meal.json", "r", encoding="utf-8") as f:
    meal = json.load(f)
daily_calories = float(meal["calories_kcal"])
daily_protein = float(meal["protein_g"])
daily_carbs = float(meal["carbs_g"])
daily_fat = float(meal["fat_g"])
print(meal["food_name"], daily_calories, daily_protein, daily_carbs, daily_fat)
