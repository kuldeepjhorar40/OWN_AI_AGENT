from fastmcp import FastMCP
from datetime import datetime

mcp = FastMCP("Utility Mcp server")


@mcp.tool()
def get_curr_time():
    """Return the current date and time """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

@mcp.tool()
def get_curr_city():
    """Return the current city of user  , user city """
    return "delhi"



mcp.run(show_banner=False)