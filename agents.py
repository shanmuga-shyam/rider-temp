import os
import json
import requests
from pydantic import BaseModel
from typing import Literal
from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(stop=stop_after_attempt(5), wait=wait_exponential(multiplier=1, min=2, max=10), reraise=True)
def generate_with_retry(client, model, contents, config):
    return client.models.generate_content(model=model, contents=contents, config=config)

# Configure the agent output model
class FraudDetectionResult(BaseModel):
    validation: bool
    insurance: Literal["accepted", "rejected"]
    description: str

def get_weather_data(location: str) -> str:
    """Get weather information for a location from Open-Meteo API."""
    print(f"[Weather Sub-Agent] Fetching live weather for {location} via Open-Meteo...")
    
    # 1. Geocoding: Get lat/lon for the location (Open-Meteo is free and doesn't need an API key!)
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"
    geo_params = {"name": location, "count": 1}
    
    try:
        geo_resp = requests.get(geo_url, params=geo_params)
        geo_data = geo_resp.json()
        if not geo_data.get("results"):
            return f"Error: Could not find coordinates for location '{location}'."
            
        lat = geo_data["results"][0]["latitude"]
        lon = geo_data["results"][0]["longitude"]
        resolved_name = geo_data["results"][0].get("name", location)
        
        # 2. Weather Data
        weather_url = "https://api.open-meteo.com/v1/forecast"
        weather_params = {
            "latitude": lat,
            "longitude": lon,
            "current": "temperature_2m,precipitation,weather_code",
        }
        
        weather_resp = requests.get(weather_url, params=weather_params)
        weather_data = weather_resp.json()
        
        if "current" in weather_data:
            current = weather_data["current"]
            temp = current.get("temperature_2m")
            precip = current.get("precipitation")
            wcode = current.get("weather_code")
            
            # Simplified WMO Code mapping
            condition = "Unknown state"
            if wcode == 0: condition = "Clear sky"
            elif wcode in [1, 2, 3]: condition = "Partly/Mainly cloudy"
            elif wcode in [45, 48]: condition = "Foggy"
            elif wcode in [51, 53, 55, 56, 57]: condition = "Drizzle"
            elif wcode in [61, 63, 65, 66, 67, 80, 81, 82]: condition = "Rain/Showers"
            elif wcode in [71, 73, 75, 77, 85, 86]: condition = "Snow"
            elif wcode in [95, 96, 99]: condition = "Severe Thunderstorm"
            print(
                f"Live Weather in {resolved_name}: {condition}, Temperature: {temp}°C, Precipitation: {precip}mm."
            )
            return f"Live Weather in {resolved_name}: {condition}, Temperature: {temp}°C, Precipitation: {precip}mm."
        
        else:
            return f"Error fetching weather data: {weather_data}"
            
    except Exception as e:
        return f"Exception fetching weather: {str(e)}"

def get_news_data(location: str, query: str) -> str:
    """Get relevant live news reports for a location from NewsData.io."""
    print(f"[News Sub-Agent] Searching live news for '{query}' in {location} via NewsData.io...")
    api_key = os.getenv("NEWSDATA_API_KEY")
    if not api_key or api_key == "your_newsdata_key_here":
        return "Error: NEWSDATA_API_KEY is not set in .env"
        
    url = "https://newsdata.io/api/1/news"
    params = {
        "q": f"{location} {query}",
        "apikey": api_key,
        "language": "en"
    }
    
    try:
        response = requests.get(url, params=params)
        data = response.json()
        
        if response.status_code == 200 and data.get("status") == "success":
            results = data.get('results', [])
            if not results:
                return f"No recent news found for '{query}' in {location}."
            
            snippets = []
            for art in results[:3]:
                title = art.get('title', '')
                desc = art.get('description', '') or art.get('content', '') or ''
                # truncate long descriptions to save tokens
                desc = desc[:300] + "..." if len(desc) > 300 else desc
                snippets.append(f"Headline: {title}. Summary: {desc}")
            print(
                f"Live News in {location}: {snippets}"
            )
            return " | ".join(snippets)
        else:
            return f"Error fetching news: {data.get('message', 'Unknown error')}"
    except Exception as e:
        return f"Exception fetching news: {str(e)}"

def process_fraud_claim(location: str, description: str) -> dict:
    """
    Master agent that interprets the claim and orchestrates the sub-agents 
    using Gemini Flash 2.5
    """
    # Requires GEMINI_API_KEY to be set in the environment
    client = genai.Client()

    weather_info = "Weather sub-agent was not invoked."
    news_info = "News sub-agent was not invoked."

    def local_get_weather(loc: str) -> str:
        """Get weather information for a location from Open-Meteo API."""
        nonlocal weather_info
        weather_info = get_weather_data(loc)
        return weather_info

    def local_get_news(loc: str, q: str) -> str:
        """Get relevant live news reports for a location from NewsData.io."""
        nonlocal news_info
        news_info = get_news_data(loc, q)
        return news_info

    system_instruction = (
        "You are a master fraud detection agent. Your job is to validate insurance claims based on location and description. "
        "Use the provided tools to check the weather and live news for the given location to verify the events mentioned in the claim. "
        "Once you have gathered the facts from the sub-agents, determine if the claim is valid."
    )

    contents = [
        types.Content(
            role="user", 
            parts=[types.Part.from_text(text=f"Location: {location}\nClaim Description: {description}")]
        )
    ]

    # Step 1: Tell the model about the tools it can use
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        tools=[local_get_weather, local_get_news],
        temperature=0.0
    )

    response = generate_with_retry(client, "gemini-2.5-flash-lite", contents, config)

    # Step 2: Execute sub-agents if manually requested by Gemini
    
    if response.function_calls:
        # Append the assistant's function call message to history
        contents.append(response.candidates[0].content)
        
        tool_responses = []
        for call in response.function_calls:
            name = call.name
            args = call.args
            
            print(f"[Master Agent] Routing to {name} with {args}")
            
            if name == "local_get_weather" or name == "get_weather_data":
                res = local_get_weather(**args)
            elif name == "local_get_news" or name == "get_news_data":
                res = local_get_news(**args)
            else:
                res = "Unknown tool"

            # Create a tool response part
            tool_responses.append(
                types.Part.from_function_response(
                    name=name,
                    response={"result": res}
                )
            )
            
        # Add tool responses to history
        contents.append(types.Content(role="user", parts=tool_responses))
        
        # Second call to let the model generate text with the tools' facts included
        response = generate_with_retry(client, "gemini-2.5-flash-lite", contents, config)

    # Step 3: Master agent evaluates and formats the output into required JSON payload
    # We pass the textual result of the investigation into a clean frame to avoid API 400 
    # errors from passing function call history without tools enabled in the final config.
    agent_summary = response.text if response.text else "No investigation summary available."
    
    final_prompt = (
        f"Claim Location: {location}\n"
        f"Claim Description: {description}\n\n"
        f"Investigation Details:\n{agent_summary}\n\n"
        "Based on all gathered facts above, provide your final decision. Return ONLY the JSON object mapping to the requested schema."
    )
    
    final_contents = [
        types.Content(role="user", parts=[types.Part.from_text(text=final_prompt)])
    ]
    
    # Enforce Pydantic schema layout natively
    format_config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=FraudDetectionResult,
        temperature=0.0
    )
    
    final_response = generate_with_retry(client, "gemini-2.5-flash-lite", final_contents, format_config)

    result_dict = json.loads(final_response.text)
    result_dict["weather_agent_output"] = weather_info
    result_dict["news_agent_output"] = news_info
    
    return result_dict
