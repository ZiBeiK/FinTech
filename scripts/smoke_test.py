from common.llm_client import call_llm


def main():
    result = call_llm(
        'Return a JSON object.',
        'Return JSON with answer equal to 4 for 2+2.',
    )
    print(result['data'], result['model'], result['input_tokens'], result['output_tokens'])


if __name__ == '__main__':
    main()
