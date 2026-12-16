# Capstone Project

## Data Dictionary

### orders.csv (raw, deliberately dirty)

| Column | Meaning | Data quality notes |
|---|---|---|
| order_id | Order identifier | |
| customer_id | Joins to `customers.csv` | |
| restaurant_id | Joins to `restaurants.csv` | |
| order_ts | Order time | Stored as text in two formats: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` |
| city | City of the order | Inconsistent case, stray spaces, and the spelling "Bangalore" |
| items | Number of items | |
| order_value_inr | Basket value in Indian Rupees | Some rows stored as text, such as `INR 1,240` |
| distance_km | Restaurant-to-customer distance | |
| prep_time_min | Kitchen preparation time | |
| rider_load | Orders already assigned to the rider | |
| weather | Weather at order time (`clear`, `rain`, `heavy_rain`) | May contain the text `NA` |
| payment_mode | Payment method used | |
| promo_used | Whether a promo was used (0/1) | |
| delivery_time_min | Target of Part B, Stage 1 (ETA) | |
| cancelled | Target of Part B, Stage 2 (cancellation risk), 0/1 | |
| refund_issued | Whether a refund was issued (0/1) | Recorded after the order outcome |

## Other Files

- **restaurants.csv**: `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3).
- **customers.csv**: `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments; used in Part C).
- **interactions.csv**: `user_id`, `restaurant_id`, `rating` (1 to 5). A separate rating panel: `user_id` is not the `customer_id` of `customers.csv`.
- **tickets.csv**: `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`).
- **help_center.json, golden_set.json**: 18 policy documents (`doc_id`, `text`) and 16 questions with the `expected_doc_id` that answers each.
- **anomaly_truth.csv**: `order_id` of the 120 orders into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected. Use it only to score anomaly detectors in Part C.

