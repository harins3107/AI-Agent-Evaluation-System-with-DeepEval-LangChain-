from pydantic import BaseModel, Field


class Answer(BaseModel):
    answer: str = Field(description="The final response to the user's question or refund request.")
    conversation: bool = Field(
        description=(
            "Whether the conversation should continue. Set to False once the request is "
            "resolved or a refund decision has been made; set to True if more user input "
            "(such as a missing or valid username) is still needed."
        ),
        default=True,
    )


class PurchaseItem(BaseModel):
    name: str = Field(description="Exact name of the purchased item.")