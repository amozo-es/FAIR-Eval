
import ast
import json
import re

def extract_json_from_markdown(text):
    """
    Extracts a JSON object from:
    - An already parsed dict or list
    - A directly valid JSON string
    - A Python-syntax string (e.g. single quotes)
    - A Markdown block formatted as ```json ... ```
    """
    # If it is already a dict or a list, return it as is
    if isinstance(text, (dict, list)):
        return text

    # If it is a string, try several strategies
    if isinstance(text, str):
        # If it is a reasoning model, remove <think> tags and their content
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)

        # TYPICAL JSON FORMATTING FAILS BY MODELS
        # 1. Remove newlines followed immediately by double quotes (no spaces or tabs in between), which appear at the end of content
        text = re.sub(r'\n(?=")', '', text)
    
        # 2. Remove trailing commas followed by any combination of spaces, tabs, or newlines before a closing brace
        text = re.sub(r',\s*}', '}', text)
        
        # 1. Try parsing as standard JSON
        try:
            output = json.loads(text)
            return output
        except json.JSONDecodeError:
            pass

        # 2. Try parsing as Python structure (dict with single quotes, etc.)
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            pass
        
        # If it starts with ```json, ensure it ends with ```
        if text.strip().startswith("```json"):
            if not text.rstrip().endswith('```'):
                if not text.rstrip().endswith('}'):
                    if not text.rstrip().endswith('"'):
                        text = text.rstrip() + '"'
                    text = text.rstrip() + '}'
                text = text.rstrip() + '\n```'
            else:  # ends with ```
                if not re.search(r'}\s*```$', text) and not re.search(r']\s*```$', text):
                    # there is no closing }, there might be a "
                    if not re.search(r'"\s*```$', text):
                        # replace the final \s*```$ with "}\n```$
                        text = re.sub(r'\s*```$', '"}\n```', text)
                    else:
                        text = re.sub(r'\s*```$', '}\n```', text)
                elif not re.search(r'"\s*}\s*```$', text):
                    # replace the final \s*}\s*```$ with "}\n```$
                    text = re.sub(r'\s*}\s*```$', '"\n}\n```', text)
                    

        # 3. Look for Markdown block labeled as ```json ... ```
        pattern = re.compile(
            r"```json\s*\n"                # opening block with ```json and newline
            r"(?P<json>(?:\{[\s\S]*?\}|\[[\s\S]*?\]))"  # capture all of the JSON object or array
            r"\s*\n```",                   # potential space, newline and closing block ```
            re.DOTALL
        )
        
        match = pattern.search(text)
        if match:
            json_str = match.group('json')
            try:
                output = json.loads(json_str)
                return output
            except json.JSONDecodeError:
                pass

        # 4. If everything fails, raise an exception
        raise ValueError("No valid JSON block was found in the response:\n" + str(text))

    raise TypeError("The argument must be a str, dict, or list.")