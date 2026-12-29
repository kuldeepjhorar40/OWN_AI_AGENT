from fastmcp import FastMCP
import logging
from rag import search

logger = logging.getLogger(__name__)
mcp = FastMCP("Knowledge Base MCP Server")


@mcp.tool()
def search_knowledge_base(query):
    """Search the organization's knowledge base and return relevant information based on the user's query.Searches the Zorvex Technologies company knowledge base: leave, medical, HR, hiring, tech, incident reports and travel expense policies. Use it for any question about company policies or documents."""
    logger.info(f"📚 Knowledge base search : {query}")
    results = search(query , top_k = 2)
    
    for r in results:
        logger.info(
            f"Score: {r['score']:.2f} - "
            f"Source: {r['source']} #{r['chunk_id']}"
        )

    ### -----1. one way to return output ------
    # output_string = ""
    # # Display search results
    # for r in results:
    #     output_string += f"score: {r['score']:.2f} - source: {r["source"]} - size: {r["size"]} - text: {r["text"]} \n"
    #return output_string

    ### -----2. one way to return output  ------
    blocks = []
    for r  in results :
        sourceFileName = r['source']
        chunk_id = r['chunk_id']
        chunkText = r['text']
        header = f"[{sourceFileName}]  #{chunk_id}"
        block  = f"{header}\n{chunkText}"
        blocks.append(block)

    return "\n\n".join(blocks)


if __name__ == "__main__":
    mcp.run()


