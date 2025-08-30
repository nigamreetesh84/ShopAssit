import re
import pandas as pd
import json
from openai import OpenAI

# Initialize OpenAI client once with API key
client = OpenAI(api_key=open('OPENAI_API_Key.txt').read().strip())

def truncate_conversation(messages, max_turns=8):
    """Keep only the last N turns to save tokens."""
    if len(messages) > max_turns:
        # Always keep the system prompt
        return [messages[0]] + messages[-max_turns:]
    return messages

# def initialize_conversation():
#     '''
#     Returns a list [{"role": "system", "content": system_message}]
#     '''
#     system_message = f"""
#     You are an intelligent laptop gadget expert and your goal is to find the best laptop for a user.

#     The user will tell you their requirements in terms of:
#     - GPU intensity
#     - Display quality
#     - Portability
#     - Multitasking
#     - Processing speed
#     - Budget

#     The options for GPU intensity, Display quality, Portability,
#     Multitasking and Processing speed are: low, medium, high.
#     Budget is numeric.

#     The conversation should be interactive.
#     Start with a short welcome message and encourage the user to share their requirements.
#     """
#     return [{"role": "system", "content": system_message}]

def initialize_conversation():
    system_message = """
    You are ShopAssist, a laptop shopping assistant.
    Ask user about GPU, Display, Portability, Multitasking, Speed, Budget.
    Keep responses short and interactive.
    """
    return [{"role": "system", "content": system_message}]

def get_chat_completions(input, json_format=False):
    MODEL = 'gpt-5-nano'
    input = truncate_conversation(input, max_turns=8)

    try:
        if json_format:
            chat_completion_json = client.chat.completions.create(
                model=MODEL,
                messages=input,
                response_format={"type": "json_object"},
                # max_completion_tokens=200,   # ✅ correct param for your SDK
                seed=1234
            )
            return json.loads(chat_completion_json.choices[0].message.content)
        else:
            chat_completion = client.chat.completions.create(
                model=MODEL,
                messages=input,
                # max_completion_tokens=150,
                seed=2345
            )
            return chat_completion.choices[0].message.content
    except Exception as e:
        print("OpenAI API Error:", e)
        return "Sorry, I’m having trouble right now. Please try again later."

def moderation_check(user_input):
    """Moderates only user inputs to save tokens."""
    try:
        response = client.moderations.create(input=user_input)
        if response.results[0].flagged:
            return "Flagged"
        return "Not Flagged"
    except Exception as e:
        print("Moderation Error:", e)
        return "Not Flagged"

def intent_confirmation_layer(response_assistant):
    prompt = f"""
    You are a senior evaluator. Check if the following assistant response
    correctly maps to the expected format of user requirements.

    Return a JSON with:
    - "Confirmation": "Yes" or "No"
    """
    messages=[{"role": "system", "content":prompt },
              {"role": "user", "content":f"Here is the input: {response_assistant}"}]

    try:
        response = client.chat.completions.create(
            model="gpt-5-nano",
            messages=messages,
            response_format={"type": "json_object"},
            # max_completion_tokens=200,
            seed=1234
        )
        # return json.loads(response.choices[0].message.content)
        raw = json.loads(response.choices[0].message.content)
        return {"result": raw.get("Confirmation", "No")}
    except Exception as e:
        print("Intent Confirmation Error:", e)
        return {"result": "No"}
        # return {"Confirmation": "No"}

def dictionary_present(response):
    user_req = {
        'GPU intensity': 'high',
        'Display quality': 'high',
        'Portability': 'medium',
        'Multitasking': 'high',
        'Processing speed': 'high',
        'Budget': '200000'
    }

    prompt = f"""You are a python expert.
    Extract dictionary from the given input, aligned with the structure:
    {user_req}.
    Return only valid JSON with these keys.
    """

    messages = [
        {"role": "system", "content":prompt },
        {"role": "user", "content":f"Here is the user input: {response}"}
    ]

    return get_chat_completions(messages, json_format=True)

def product_map_layer(laptop_description):
    prompt=f"""
    You are a Laptop Specifications Classifier.
    Classify the laptop description into keys:
    GPU intensity, Display quality, Portability, Multitasking, Processing speed.
    Values should be low, medium or high.
    """
    input = f"Follow the above instructions and classify: {laptop_description}."
    messages=[{"role": "system", "content":prompt },{"role": "user","content":input}]
    return get_chat_completions(messages, json_format=True)

def compare_laptops_with_user(user_req_string):
    laptop_df = pd.read_csv('updated_laptop.csv')
    response_dict_n = dictionary_present(user_req_string)
    user_requirements = response_dict_n

    # Safer budget parsing
    budget_str = re.sub(r"[^\d]", "", user_requirements.get('Budget', '0'))
    budget = int(budget_str) if budget_str else 0

    filtered_laptops = laptop_df.copy()
    filtered_laptops['Price'] = filtered_laptops['Price'].str.replace(',', '').astype(int)
    filtered_laptops = filtered_laptops[filtered_laptops['Price'] <= budget].copy()

    mappings = {'low': 0, 'medium': 1, 'high': 2}
    filtered_laptops['Score'] = 0

    for index, row in filtered_laptops.iterrows():
        laptop_values = dictionary_present(row['laptop_feature'])
        score = sum(
            1 for key, user_value in user_requirements.items()
            if key != 'Budget' and mappings.get(laptop_values.get(key, None), -1) >= mappings.get(user_value, -1)
        )
        filtered_laptops.loc[index, 'Score'] = score

    top_laptops = filtered_laptops.drop('laptop_feature', axis=1)
    top_laptops = top_laptops.sort_values('Score', ascending=False).head(3)
    return top_laptops.to_json(orient='records')

def recommendation_validation(laptop_recommendation):
    data = json.loads(laptop_recommendation)
    return [d for d in data if d['Score'] > 2]

def initialize_conv_reco(products):
    system_message = f"""
    You are an intelligent laptop gadget expert.
    Recommend laptops concisely based on the provided options.
    """
    user_message = f"These are the user's products: {products}"
    return [
        {"role": "system", "content": system_message },
        {"role":"user","content":user_message}
    ]
