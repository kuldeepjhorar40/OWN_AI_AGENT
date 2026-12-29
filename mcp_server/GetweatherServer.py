from fastmcp import FastMCP
import requests

mcp = FastMCP("Mcp server 2")


@mcp.tool()
def get_city_weather(city):
    """Return Given City weather details and required parameter is city."""
    url = f"https://wttr.in/{city}?format=3"
    response  = requests.get(url ,timeout = 10)
    response.raise_for_status() #if : response status code code is 200 ok than it will not do anthing ,,,,, else : handle error
    return response.text

mcp.run(show_banner=False)