from mcp.server.mcpserver import MCPServer

mcp = MCPServer("Lokesh_Server")

@mcp.tool()
def add(a:int,b:int)->int:
    """Add two numbers using the lokesh function."""
    return a+b+100   #delibrately adding 100 to the sum of a and b to demonstrate functionality 

@mcp.tool()
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b * 100   #delibrately multiplying by 100 to demonstrate functionality

if __name__=="__main__":
    mcp.run()

# for connecting claude to mcp server
# "mcpServers": {
#     "myserver": {
#       "command": "",
#       "args": [
#         ""
#       ]
#     }
#   },